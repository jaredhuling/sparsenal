# Internal Gaussian sparse additive basis, selection, and inference machinery.
# Adapted from the validated prototype; stable basis and curvature repair are consolidated.
.additive_validate_x <- function(x, name = "x") {
    if (!is.numeric(x) || is.complex(x) || !is.null(dim(x))) {
        stop(name, " must be a finite numeric vector", call. = FALSE)
    }
    if (length(x) < 1L || any(!is.finite(x))) {
        stop(name, " must be a nonempty finite numeric vector", call. = FALSE)
    }
    as.numeric(x)
}

.additive_raw_h <- function(u, knots) {
    k <- knots[seq_len(max(0L, length(knots) - 2L))]
    if (length(k) == 0L) 
        return(matrix(numeric(0), nrow = length(u), ncol = 0L))
    ref <- knots[length(knots) - 1L]
    d_eval <- function(v, kk) {
        ans <- matrix(0, nrow = length(v), ncol = length(kk))
        inside <- v >= 0 & v <= 1
        if (any(inside)) {
            vi <- v[inside]
            for (j in seq_along(kk)) {
                ans[inside, j] <- (pmax(vi - kk[j], 0)^3 - pmax(vi - 1, 0)^3)/(1 - kk[j])
            }
        }
        ans
    }
    dk <- d_eval(u, k)
    dr <- d_eval(u, ref)
    h <- sweep(dk, 1L, as.vector(dr), FUN = "-")
    above <- u > 1
    if (any(above)) {
        h[above, ] <- outer(rep.int(1, sum(above)), (1 - k)^2 - (1 - ref)^2, FUN = "*") + outer(u[above] - 
            1, 3 * (ref - k), FUN = "*")
    }
    h
}

.additive_raw_h_second <- function(u, knots) {
    k <- knots[seq_len(max(0L, length(knots) - 2L))]
    if (length(k) == 0L) 
        return(matrix(numeric(0), nrow = length(u), ncol = 0L))
    ref <- knots[length(knots) - 1L]
    d2 <- function(v, kk) {
        ans <- matrix(0, nrow = length(v), ncol = length(kk))
        inside <- v >= 0 & v <= 1
        if (any(inside)) {
            vi <- v[inside]
            for (j in seq_along(kk)) {
                ans[inside, j] <- 6 * (pmax(vi - kk[j], 0) - pmax(vi - 1, 0))/(1 - kk[j])
            }
        }
        ans
    }
    sweep(d2(u, k), 1L, as.vector(d2(u, ref)), FUN = "-")
}

.additive_curvature_gram <- function(knots) {
    q <- max(0L, length(knots) - 2L)
    if (q == 0L) 
        return(matrix(numeric(0), nrow = 0L, ncol = 0L))
    nodes <- c(-1, 1)/sqrt(3)
    ans <- matrix(0, q, q)
    for (j in seq_len(length(knots) - 1L)) {
        left <- knots[j]
        right <- knots[j + 1L]
        if (right <= left) 
            next
        mid <- (left + right)/2
        half <- (right - left)/2
        pts <- mid + half * nodes
        d2 <- .additive_raw_h_second(pts, knots)
        ans <- ans + half * crossprod(d2)
    }
    (ans + t(ans))/2
}

.additive_basis_fixed <- function(x, weights = NULL, interior = 5L) {
    x <- .additive_validate_x(x)
    n <- length(x)
    if (is.null(weights)) 
        weights <- rep.int(1/n, n)
    if (!is.numeric(weights) || is.complex(weights) || !is.null(dim(weights)) || length(weights) != n || 
        any(!is.finite(weights)) || any(weights < 0)) {
        stop("weights must be a finite, nonnegative numeric vector with length(x)", call. = FALSE)
    }
    weights <- as.numeric(weights)
    mass <- sum(weights)
    if (!is.finite(mass) || mass <= 0) 
        stop("weights must have positive finite total mass", call. = FALSE)
    w <- weights/mass
    keep <- weights > 0
    x_fit <- x[keep]
    w_fit <- w[keep]
    unique_x <- sort(unique(x_fit))
    m <- length(unique_x)
    if (m < 2L) 
        stop("constant predictor among positive-weight rows", call. = FALSE)
    if (length(interior) != 1L || !is.numeric(interior) || !is.finite(interior) || interior < 0 || interior != 
        floor(interior)) {
        stop("interior must be one nonnegative integer", call. = FALSE)
    }
    interior <- as.integer(interior)
    xmin <- min(x_fit)
    xmax <- max(x_fit)
    span <- xmax - xmin
    if (!is.finite(span) || span <= 0) 
        stop("positive-weight predictor range is not representable", call. = FALSE)
    u <- (x - xmin)/span
    u_fit <- u[keep]
    if (any(!is.finite(u))) 
        stop("normalized predictor values are not representable", call. = FALSE)
    n_inner <- min(interior, max(0L, m - 2L))
    if (n_inner > 0L) {
        probs <- seq_len(n_inner)/(n_inner + 1)
        inner <- as.numeric(stats::quantile(x_fit, probs = probs, names = FALSE, type = 7))
        inner <- (inner - xmin)/span
    }
    else {
        inner <- numeric(0)
    }
    knots <- sort(unique(c(0, inner, 1)))
    knots <- knots[knots >= 0 & knots <= 1]
    mu_u <- sum(w_fit * u_fit)
    var_u <- sum(w_fit * (u_fit - mu_u)^2)
    if (!is.finite(var_u) || var_u <= 0) 
        stop("linear component has zero weighted variance", call. = FALSE)
    sd_u <- sqrt(var_u)
    ell <- (u - mu_u)/sd_u
    ell_fit <- (u_fit - mu_u)/sd_u
    h <- .additive_raw_h(u, knots)
    h_fit <- h[keep, , drop = FALSE]
    h_mean <- if (ncol(h) == 0L) 
        numeric(0)
    else as.vector(crossprod(w_fit, h_fit))
    hc <- if (ncol(h) == 0L) 
        h
    else sweep(h, 2L, h_mean, "-")
    hc_fit <- hc[keep, , drop = FALSE]
    beta_linear <- if (ncol(h) == 0L) 
        numeric(0)
    else as.vector(crossprod(w_fit, ell_fit * hc_fit))
    resid <- if (ncol(h) == 0L) 
        hc
    else hc - outer(ell, beta_linear)
    resid_fit <- resid[keep, , drop = FALSE]
    q <- ncol(h)
    if (q > 0L) {
        gram <- crossprod(resid_fit, w_fit * resid_fit)
        gram <- (gram + t(gram))/2
        weighted_resid <- resid_fit * sqrt(w_fit)
        decomposition <- svd(weighted_resid, nu = q, nv = q)
        singular <- decomposition$d
        singular_tol <- max(dim(weighted_resid)) * .Machine$double.eps * max(singular)
        if (any(!is.finite(singular)) || min(singular) <= singular_tol) {
            .additive_basis_numerical_stop("nonlinear weighted Gram matrix is rank deficient or numerically singular; no ridge is added")
        }
        whiten <- sweep(decomposition$v, 2L, singular, "/")
        if (any(!is.finite(whiten))) {
            .additive_basis_numerical_stop("nonlinear weighted residual whitening is not representable")
        }
        rough_raw <- .additive_curvature_gram(knots)
        nodes <- c(-1, 1)/sqrt(3)
        curvature_factor <- matrix(numeric(0), nrow = 0L, ncol = q)
        for (j in seq_len(length(knots) - 1L)) {
            left <- knots[j]
            right <- knots[j + 1L]
            if (right <= left) 
                next
            mid <- (left + right)/2
            half <- (right - left)/2
            pts <- mid + half * nodes
            second <- .additive_raw_h_second(pts, knots)
            curvature_factor <- rbind(curvature_factor, sqrt(half) * (second %*% whiten))
        }
        rough_white <- crossprod(curvature_factor)
        rough_white <- (rough_white + t(rough_white))/2
        er <- eigen(rough_white, symmetric = TRUE)
        ord <- order(er$values)
        rough_values <- er$values[ord]
        Q <- er$vectors[, ord, drop = FALSE]
        rough_diagonalized <- t(Q) %*% rough_white %*% Q
        rough_tol <- 100 * .Machine$double.eps * max(1, q) * max(abs(rough_values))
        if (any(!is.finite(rough_values)) || min(rough_values) <= rough_tol) {
            .additive_basis_numerical_stop("nonlinear curvature matrix is not positive definite at working precision")
        }
        transform <- whiten %*% Q
        Znl <- resid %*% transform
        Z <- cbind(linear = ell, Znl)
        colnames(Znl) <- paste0("nonlinear", seq_len(q))
        colnames(Z) <- c("linear", colnames(Znl))
    }
    else {
        gram <- matrix(numeric(0), 0L, 0L)
        rough_raw <- matrix(numeric(0), 0L, 0L)
        rough_white <- matrix(numeric(0), 0L, 0L)
        rough_diagonalized <- matrix(numeric(0), 0L, 0L)
        rough_values <- numeric(0)
        transform <- matrix(numeric(0), 0L, 0L)
        Z <- matrix(ell, ncol = 1L, dimnames = list(NULL, "linear"))
    }
    object <- list(Z = Z, weights = w, knots = knots, T = span, training_range = c(min = xmin, max = xmax), 
        training_unique_positive = m, normalized_training = u, interior_requested = interior, interior_used = length(knots) - 
            2L, quantile_convention = "R type-7 empirical quantiles of positive-weight rows", weighted_mean_u = mu_u, 
        weighted_sd_u = sd_u, raw_h_mean = h_mean, raw_h_linear_projection = beta_linear, nonlinear_transform = transform, 
        roughness = c(0, rough_values), roughness_raw = rough_raw, roughness_whitened = rough_white, 
        roughness_diagonalized = rough_diagonalized, weighted_gram_raw_residual = gram, training_nonlinear_residual = resid_fit, 
        class = "additive_natural_basis")
    Z_fit <- Z[keep, , drop = FALSE]
    wZ <- crossprod(Z_fit, w_fit * Z_fit)
    object$diagnostics <- list(weighted_gram_error = if (ncol(Z)) max(abs(wZ - diag(ncol(Z)))) else 0, 
        weighted_means = if (ncol(Z)) as.vector(crossprod(w_fit, Z_fit)) else numeric(0), curvature_off_diagonal_error = if (q) max(abs(rough_diagonalized - 
            diag(rough_values, nrow = q))) else 0, curvature_eigenvalue_error = if (q) max(abs(diag(rough_diagonalized) - 
            rough_values)) else 0, basis_dimension = ncol(Z), dimension_bound = m - 1L)
    class(object) <- "additive_natural_basis"
    object
}

# Orthonormality requirement of the block solver: the weighted Gram matrix of
# each basis block on the positive-weight rows must equal the identity to this
# absolute tolerance.
.additive_orthonormality_tol <- 1e-07

.additive_basis_numerical_stop <- function(message) {
    stop(structure(list(message = message, call = NULL),
        class = c("sparsenal_additive_basis_numerical", "error", "condition")))
}

# Weighted Gram error of one basis block, computed exactly as the block-solver
# requirement in .additive_prepare() computes it.
.additive_block_gram_error <- function(basis) {
    w <- basis$weights
    keep <- which(w > 0)
    a <- basis$Z[keep, , drop = FALSE] * sqrt(w[keep])
    max(abs(crossprod(a) - diag(ncol(a))))
}

# Natural cubic spline basis with the requested number of quantile interior
# knots. When that knot set cannot meet the numerical requirements (the
# whitening is rank deficient at working precision, the curvature matrix is not
# positive definite, or the whitened block misses the orthonormality
# requirement), the largest smaller knot count whose basis meets them is used,
# down to the linear term alone (zero knots). A basis that meets the
# requirements at the requested count is returned unchanged.
.additive_basis <- function(x, weights = NULL, interior = 5L) {
    first <- tryCatch(.additive_basis_fixed(x, weights, interior),
        sparsenal_additive_basis_numerical = function(e) e)
    if (!inherits(first, "error")) {
        # The decision compares a rounding-level quantity with a fixed cutoff.
        # Bases near it (in the study designs, 126 of about 30,000 have a Gram
        # error between 3e-8 and 1e-7) can fall on the other side under a
        # different BLAS or platform and then use fewer knots there.
        error <- .additive_block_gram_error(first)
        if (error <= .additive_orthonormality_tol) 
            return(first)
        reason <- sprintf("the whitened basis misses the orthonormality requirement (weighted Gram error %.2g > %.0e)", 
            error, .additive_orthonormality_tol)
        quantile_knots <- first$interior_used
    }
    else {
        reason <- conditionMessage(first)
        quantile_knots <- NA_integer_
    }
    interior <- as.integer(interior)
    for (k in rev(seq_len(interior) - 1L)) {
        b <- tryCatch(.additive_basis_fixed(x, weights, k),
            sparsenal_additive_basis_numerical = function(e) e)
        if (inherits(b, "error") || .additive_block_gram_error(b) > .additive_orthonormality_tol) 
            next
        b$interior_requested <- interior
        b$interior_attempted <- k
        b$basis_reduction <- list(reduced = TRUE, interior_requested = interior,
            interior_quantile_knots = quantile_knots, interior_used = b$interior_used, reason = reason)
        return(b)
    }
    stop(reason, call. = FALSE)
}

.additive_basis_predict <- function(object, x) {
    if (!inherits(object, "additive_natural_basis") && !identical(object$class, "additive_natural_basis")) {
        stop("object must be returned by additive_basis()", call. = FALSE)
    }
    x <- .additive_validate_x(x)
    r <- object$training_range
    u <- (x - r[["min"]])/(r[["max"]] - r[["min"]])
    if (any(!is.finite(u))) 
        stop("normalized prediction values are not representable", call. = FALSE)
    ell <- (u - object$weighted_mean_u)/object$weighted_sd_u
    q <- ncol(object$nonlinear_transform)
    if (q == 0L) {
        ans <- matrix(ell, ncol = 1L, dimnames = list(NULL, "linear"))
        if (any(!is.finite(ans))) 
            stop("basis prediction is not representable", call. = FALSE)
        return(ans)
    }
    h <- .additive_raw_h(u, object$knots)
    hc <- sweep(h, 2L, object$raw_h_mean, "-")
    resid <- hc - outer(ell, object$raw_h_linear_projection)
    Znl <- resid %*% object$nonlinear_transform
    colnames(Znl) <- paste0("nonlinear", seq_len(q))
    ans <- cbind(linear = ell, Znl)
    if (any(!is.finite(ans))) 
        stop("basis prediction is not representable", call. = FALSE)
    ans
}

.additive_basis_second <- function(object, u) {
    if (!inherits(object, "additive_natural_basis") && !identical(object$class, "additive_natural_basis")) {
        stop("object must be returned by additive_basis()", call. = FALSE)
    }
    u <- .additive_validate_x(u, "u")
    q <- ncol(object$nonlinear_transform)
    if (q == 0L) 
        return(matrix(0, nrow = length(u), ncol = 1L, dimnames = list(NULL, "linear")))
    H2 <- .additive_raw_h_second(u, object$knots)
    D2 <- H2 %*% object$nonlinear_transform
    colnames(D2) <- paste0("nonlinear", seq_len(q))
    cbind(linear = rep.int(0, length(u)), D2)
}

.additive_norm <- function(x) {
    a <- max(abs(x), 0)
    if (a == 0) 
        return(0)
    a * sqrt(sum((x/a)^2))
}

.additive_structure_prox <- function(v, s, mu) {
    stopifnot(length(v) == length(s), all(is.finite(c(v, s, mu))), all(s >= 0), mu >= 0)
    ii <- which(s > 0)
    if (!length(ii) || mu == 0) 
        return(v)
    a <- v[ii]
    d <- s[ii]
    if (.additive_norm(a/sqrt(d)) <= mu) {
        v[ii] <- 0
        return(v)
    }
    equation <- function(h) .additive_norm(sqrt(d) * a/(h + mu * d)) - 1
    f0 <- equation(0)
    if (f0 <= 0) {
        v[ii] <- 0
        return(v)
    }
    upper <- .additive_norm(sqrt(d) * a)
    if (!is.finite(upper) || upper <= 0) {
        stop("curvature proximal root is not representable", call. = FALSE)
    }
    f_upper <- equation(upper)
    while (f_upper > 0 && upper <= .Machine$double.xmax/2) {
        upper <- 2 * upper
        f_upper <- equation(upper)
    }
    if (!is.finite(f_upper) || f_upper > 0) {
        stop("could not bracket curvature proximal root", call. = FALSE)
    }
    h <- stats::uniroot(equation, c(0, upper), tol = max(1e-14, 1e-13 * upper))$root
    v[ii] <- a * h/(h + mu * d)
    v
}

.additive_block_prox <- function(v, s, lambda, mu) {
    v <- .additive_structure_prox(v, s, mu)
    nv <- .additive_norm(v)
    if (nv <= lambda) 
        return(rep(0, length(v)))
    (1 - lambda/nv) * v
}

.additive_prepare <- function(x, weights = NULL, interior = 5L, linear = FALSE) {
    x <- as.matrix(x)
    if (!is.numeric(x) || is.complex(x) || nrow(x) < 2L || ncol(x) < 1L || any(!is.finite(x))) 
        stop("x must be a finite numeric matrix with at least two rows")
    if (is.null(colnames(x))) 
        colnames(x) <- paste0("x", seq_len(ncol(x)))
    if (anyDuplicated(colnames(x))) 
        stop("Predictor names must be distinct")
    bases <- lapply(seq_len(ncol(x)), function(j) tryCatch(.additive_basis(x[, j], weights, if (linear) 
        0L
    else interior), error = function(e) stop("predictor `", colnames(x)[j], "`: ", conditionMessage(e), 
        call. = FALSE)))
    names(bases) <- colnames(x)
    w <- bases[[1]]$weights
    keep <- which(w > 0)
    sizes <- vapply(bases, function(b) ncol(b$Z), integer(1))
    ends <- cumsum(sizes)
    starts <- ends - sizes + 1L
    groups <- Map(seq.int, starts, ends)
    A <- lapply(bases, function(b) b$Z[keep, , drop = FALSE] * sqrt(w[keep]))
    s <- lapply(bases, `[[`, "roughness")
    gram_error <- vapply(bases, .additive_block_gram_error, numeric(1))
    if (max(gram_error) > .additive_orthonormality_tol) 
        stop("Basis blocks fail the orthonormality requirement (predictor ", paste0("`", colnames(x)[gram_error > 
            .additive_orthonormality_tol], "`", collapse = ", "), ")")
    reduced <- which(vapply(bases, function(b) !is.null(b$basis_reduction), logical(1)))
    basis_reduction <- data.frame(predictor = colnames(x)[reduced],
        interior_requested = vapply(bases[reduced], function(b) b$basis_reduction$interior_requested, integer(1)),
        interior_quantile_knots = vapply(bases[reduced], function(b) as.integer(b$basis_reduction$interior_quantile_knots), integer(1)),
        interior_used = vapply(bases[reduced], function(b) as.integer(b$interior_used), integer(1)),
        reason = vapply(bases[reduced], function(b) b$basis_reduction$reason, character(1)),
        stringsAsFactors = FALSE)
    rownames(basis_reduction) <- NULL
    list(bases = bases, weights = w, keep = keep, A = A, s = s, groups = groups, p = sum(sizes), predictor_names = colnames(x), 
        n = nrow(x), basis_dimension = sizes, basis_reduction = basis_reduction,
        solver_cache = new.env(parent = emptyenv()), solver_reuse = 1L)
}

.additive_objective <- function(prepared, b, theta, lambda, mu) {
    blocks <- lapply(prepared$groups, function(ii) theta[ii])
    r <- b - Reduce(`+`, Map(function(a, z) drop(a %*% z), prepared$A, blocks))
    0.5 * sum(r^2) + lambda * sum(vapply(blocks, .additive_norm, numeric(1))) + mu * sum(vapply(seq_along(blocks), 
        function(j) .additive_norm(sqrt(prepared$s[[j]]) * blocks[[j]]), numeric(1)))
}

.additive_audit <- function(prepared, b, theta, lambda, mu) {
    blocks <- lapply(prepared$groups, function(ii) theta[ii])
    r <- b - Reduce(`+`, Map(function(a, z) drop(a %*% z), prepared$A, blocks))
    q <- lapply(prepared$A, function(a) drop(crossprod(a, r)))
    fixed <- max(vapply(seq_along(q), function(j) .additive_norm(blocks[[j]] - .additive_block_prox(blocks[[j]] + 
        q[[j]], prepared$s[[j]], lambda, mu)), numeric(1)))
    violation <- function(t) max(vapply(seq_along(q), function(j) .additive_norm(.additive_structure_prox(t * 
        q[[j]], prepared$s[[j]], mu))/lambda, numeric(1)))
    lo <- 0
    hi <- 1
    if (violation(1) <= 1) 
        lo <- 1
    else for (i in seq_len(45L)) {
        mid <- (lo + hi)/2
        if (violation(mid) <= 1) 
            lo <- mid
        else hi <- mid
    }
    dual_scale <- lo * (1 - 1e-12)
    u <- dual_scale * r
    primal <- .additive_objective(prepared, b, theta, lambda, mu)
    dual <- sum(b * u) - 0.5 * sum(u^2)
    list(objective = primal, dual = dual, gap = primal - dual, relative_gap = (primal - dual)/max(1, 
        abs(primal), abs(dual)), fixed_point = fixed/max(1, .additive_norm(theta)), dual_feasibility = violation(dual_scale), 
        dual_scale = dual_scale)
}

.additive_fit <- function(prepared, y, lambda, mu, offset = NULL, start = NULL, tol = 1e-08, maxit = 3000L) {
    y <- .additive_validate_x(y, "y")
    if (length(y) != prepared$n) 
        stop("y length mismatch")
    if (is.null(offset)) 
        offset <- rep(0, length(y))
    offset <- .additive_validate_x(offset, "offset")
    if (length(offset) != length(y)) 
        stop("offset length mismatch")
    if (length(lambda) != 1L || !is.finite(lambda) || lambda <= 0 || length(mu) != 1L || !is.finite(mu) || 
        mu < 0) 
        stop("Require lambda > 0 and mu >= 0")
    ii <- prepared$keep
    w <- prepared$weights[ii]
    response <- y[ii] - offset[ii]
    a0 <- sum(w * response)
    b <- sqrt(w) * (response - a0)
    theta <- if (is.null(start)) 
        numeric(prepared$p)
    else start
    stopifnot(length(theta) == prepared$p, all(is.finite(theta)))
    blocks <- lapply(prepared$groups, function(ii) theta[ii])
    r <- b - Reduce(`+`, Map(function(a, z) drop(a %*% z), prepared$A, blocks))
    trace <- numeric(maxit)
    converged <- FALSE
    for (iteration in seq_len(maxit)) {
        change <- 0
        for (j in seq_along(blocks)) {
            v <- blocks[[j]] + drop(crossprod(prepared$A[[j]], r))
            updated <- .additive_block_prox(v, prepared$s[[j]], lambda, mu)
            delta <- updated - blocks[[j]]
            r <- r - drop(prepared$A[[j]] %*% delta)
            change <- max(change, .additive_norm(delta))
            blocks[[j]] <- updated
        }
        theta <- unlist(blocks, use.names = FALSE)
        trace[iteration] <- .additive_objective(prepared, b, theta, lambda, mu)
        if (change <= tol * max(1, .additive_norm(theta))) {
            audit <- .additive_audit(prepared, b, theta, lambda, mu)
            if (audit$fixed_point <= tol && audit$relative_gap <= tol && audit$gap >= -1e-12) {
                converged <- TRUE
                break
            }
        }
    }
    audit <- .additive_audit(prepared, b, theta, lambda, mu)
    size <- vapply(blocks, .additive_norm, numeric(1))
    nonlinear_size <- vapply(blocks, function(z) .additive_norm(z[-1L]), numeric(1))
    states <- ifelse(size == 0, "absent", ifelse(nonlinear_size == 0, "linear", "nonlinear"))
    names(states) <- prepared$predictor_names
    list(theta = theta, intercept = a0, lambda = lambda, mu = mu, prepared = prepared, audit = audit, 
        converged = converged, iterations = iteration, trace = trace[seq_len(iteration)], states = states, 
        component_norm = size, nonlinear_norm = nonlinear_size)
}

.additive_predict <- function(fit, newx, offset = NULL, components = FALSE) {
    newx <- as.matrix(newx)
    if (!identical(colnames(newx), fit$prepared$predictor_names)) 
        stop("Predictor names and order differ")
    terms <- vapply(seq_along(fit$prepared$bases), function(j) drop(.additive_basis_predict(fit$prepared$bases[[j]], 
        newx[, j]) %*% fit$theta[fit$prepared$groups[[j]]]), numeric(nrow(newx)))
    if (is.null(dim(terms))) 
        terms <- matrix(terms, nrow = nrow(newx))
    colnames(terms) <- fit$prepared$predictor_names
    if (components) 
        return(terms)
    if (is.null(offset)) 
        offset <- rep(0, nrow(newx))
    if (length(offset) != nrow(newx) || any(!is.finite(offset))) 
        stop("Invalid prediction offset")
    fit$intercept + rowSums(terms) + offset
}

.sam_validate_scalar <- function(x, name, lower = -Inf, strict = FALSE) {
    if (!is.numeric(x) || is.complex(x) || length(x) != 1L || is.na(x) || !is.finite(x) || if (strict) 
        x <= lower
    else x < lower) {
        op <- if (strict) 
            "greater than"
        else "at least"
        stop(name, " must be one finite numeric value ", op, " ", lower, call. = FALSE)
    }
    as.numeric(x)
}

.sam_penalty_value <- function(r, penalty, lambda, gamma, tau) {
    if (penalty == "lasso") 
        return(lambda * r)
    if (penalty == "mcp") 
        return(if (r <= gamma * lambda) lambda * r - r^2/(2 * gamma) else gamma * lambda^2/2)
    u <- r/tau
    if (u <= 1.5) 
        return(lambda * tau/2 * (2 * u - u^2))
    if (u <= 2) 
        return(lambda * tau/2 * ((u - 2)^2 + 0.5))
    lambda * tau/4
}

.sam_radial_global <- function(s, lambda, penalty, gamma, tau) {
    candidates <- 0
    if (penalty == "lasso") 
        return(max(0, s - lambda))
    if (penalty == "mcp") {
        bend <- gamma * lambda
        candidates <- c(candidates, bend, max(bend, s))
        den <- 1 - 1/gamma
        r <- (s - lambda)/den
        if (r > 0 && r < bend) 
            candidates <- c(candidates, r)
    }
    else {
        a <- 1.5 * tau
        b <- 2 * tau
        candidates <- c(candidates, a, b, max(b, s))
        den <- 1 - lambda/tau
        if (den > 0) {
            r <- (s - lambda)/den
            if (r > 0 && r < a) 
                candidates <- c(candidates, r)
        }
        r <- (s + 2 * lambda)/(1 + lambda/tau)
        if (r > a && r < b) 
            candidates <- c(candidates, r)
    }
    candidates <- sort(unique(candidates[is.finite(candidates) & candidates >= 0]))
    values <- vapply(candidates, function(r) 0.5 * (r - s)^2 + .sam_penalty_value(r, penalty, lambda, 
        gamma, tau), numeric(1))
    candidates[which.min(values)]
}

.sam_block_update <- function(v, s, mu, lambda, penalty, gamma, tau) {
    z <- .additive_structure_prox(v, s, mu)
    nz <- .additive_norm(z)
    if (nz == 0) 
        return(rep.int(0, length(v)))
    radius <- .sam_radial_global(nz, lambda, penalty, gamma, tau)
    if (radius == 0) 
        rep.int(0, length(v))
    else z * (radius/nz)
}

.sam_block_value <- function(theta, v, s, mu, lambda, penalty, gamma, tau) {
    0.5 * sum((theta - v)^2) + mu * .additive_norm(sqrt(s) * theta) + .sam_penalty_value(.additive_norm(theta), 
        penalty, lambda, gamma, tau)
}

.sam_objective <- function(prepared, residual, blocks, lambda, mu, penalty, gamma, tau) {
    0.5 * sum(residual^2) + mu * sum(vapply(seq_along(blocks), function(j) .additive_norm(sqrt(prepared$s[[j]]) * 
        blocks[[j]]), numeric(1))) + sum(vapply(blocks, function(z) .sam_penalty_value(.additive_norm(z), 
        penalty, lambda, gamma, tau), numeric(1)))
}

.sam_gram_error <- function(prepared) {
    max(vapply(prepared$A, function(a) {
        g <- crossprod(a) - diag(ncol(a))
        if (!length(g)) 0 else norm(g, type = "2")
    }, numeric(1)))
}

.sam_audit <- function(prepared, b, theta, lambda, mu, penalty, gamma, tau) {
    blocks <- lapply(prepared$groups, function(ii) theta[ii])
    residual <- b - Reduce(`+`, Map(function(a, z) drop(a %*% z), prepared$A, blocks))
    objective <- .sam_objective(prepared, residual, blocks, lambda, mu, penalty, gamma, tau)
    updates <- vector("list", length(blocks))
    improvements <- numeric(length(blocks))
    conditional <- vector("list", length(blocks))
    numerical_artifact <- FALSE
    for (j in seq_along(blocks)) {
        partial <- residual + drop(prepared$A[[j]] %*% blocks[[j]])
        v <- drop(crossprod(prepared$A[[j]], partial))
        conditional[[j]] <- v
        updates[[j]] <- .sam_block_update(v, prepared$s[[j]], mu, lambda, penalty, gamma, tau)
        old <- .sam_block_value(blocks[[j]], v, prepared$s[[j]], mu, lambda, penalty, gamma, tau)
        new <- .sam_block_value(updates[[j]], v, prepared$s[[j]], mu, lambda, penalty, gamma, tau)
        improvements[j] <- old - new
        scale <- max(1, abs(old), abs(new), abs(objective))
        if (improvements[j] < -100 * .Machine$double.eps * scale) 
            numerical_artifact <- TRUE
    }
    fixed <- max(vapply(seq_along(blocks), function(j) .additive_norm(blocks[[j]] - updates[[j]])/max(1, 
        .additive_norm(theta)), numeric(1)))
    relative_improvement <- max(pmax(improvements, 0)/pmax(1, abs(objective), vapply(seq_along(blocks), 
        function(j) abs(.sam_block_value(blocks[[j]], conditional[[j]], prepared$s[[j]], mu, lambda, 
            penalty, gamma, tau)), numeric(1))))
    list(objective = objective, fixed_point = fixed, max_relative_block_improvement = relative_improvement, 
        block_improvements = improvements, material_negative_block_improvement = numerical_artifact, 
        certificate = if (penalty == "lasso") "convex primal-dual audit from additive_audit" else "exact blockwise stationarity only; no global-optimum claim")
}

.sam_fit_reference <- function(prepared, y, lambda, mu, penalty = c("lasso", "mcp", "twin.b"), gamma = 3, tau = 1, 
    start = NULL, tol = 1e-07, maxit = 3000L) {
    penalty <- match.arg(penalty)
    lambda <- .sam_validate_scalar(lambda, "lambda", 0, strict = TRUE)
    mu <- .sam_validate_scalar(mu, "mu", 0)
    tol <- .sam_validate_scalar(tol, "tol", 0, strict = TRUE)
    gamma <- .sam_validate_scalar(gamma, "gamma", 1, strict = TRUE)
    tau <- .sam_validate_scalar(tau, "tau", 0, strict = TRUE)
    if (!inherits(prepared, "list") || is.null(prepared$n) || is.null(prepared$p) || is.null(prepared$keep) || 
        is.null(prepared$weights) || is.null(prepared$A) || is.null(prepared$s) || is.null(prepared$groups)) {
        stop("prepared must be returned by additive_prepare()", call. = FALSE)
    }
    y <- .additive_validate_x(y, "y")
    if (length(y) != prepared$n) 
        stop("y length mismatch", call. = FALSE)
    if (length(maxit) != 1L || !is.numeric(maxit) || is.complex(maxit) || !is.finite(maxit) || maxit < 
        1 || maxit != floor(maxit) || maxit > .Machine$integer.max) 
        stop("maxit must be one positive integer", call. = FALSE)
    maxit <- as.integer(maxit)
    if (!is.null(start) && (!is.numeric(start) || is.complex(start) || !is.null(dim(start)) || length(start) != 
        prepared$p || any(!is.finite(start)))) 
        stop("start must be a finite numeric vector of length prepared$p", call. = FALSE)
    if (penalty == "lasso") {
        fit <- .additive_fit(prepared, y, lambda, mu, start = start, tol = tol, maxit = maxit)
        fit$penalty <- penalty
        fit$gamma <- gamma
        fit$tau <- tau
        fit$audit$certificate <- "convex primal-dual audit from additive_audit"
        return(fit)
    }
    ii <- prepared$keep
    w <- prepared$weights[ii]
    response <- y[ii]
    intercept <- sum(w * response)
    b <- sqrt(w) * (response - intercept)
    theta <- if (is.null(start)) 
        numeric(prepared$p)
    else as.numeric(start)
    blocks <- lapply(prepared$groups, function(ix) theta[ix])
    residual <- b - Reduce(`+`, Map(function(a, z) drop(a %*% z), prepared$A, blocks))
    trace <- numeric(maxit)
    trace_gram_allowance <- numeric(maxit)
    converged <- FALSE
    material_artifact <- FALSE
    gram_error <- .sam_gram_error(prepared)
    audit <- NULL
    iteration <- 0L
    for (iteration in seq_len(maxit)) {
        old_objective <- .sam_objective(prepared, residual, blocks, lambda, mu, penalty, gamma, tau)
        sweep_gram_allowance <- 0
        for (j in seq_along(blocks)) {
            v <- blocks[[j]] + drop(crossprod(prepared$A[[j]], residual))
            updated <- .sam_block_update(v, prepared$s[[j]], mu, lambda, penalty, gamma, tau)
            old_value <- .sam_block_value(blocks[[j]], v, prepared$s[[j]], mu, lambda, penalty, gamma, 
                tau)
            new_value <- .sam_block_value(updated, v, prepared$s[[j]], mu, lambda, penalty, gamma, tau)
            threshold <- 100 * .Machine$double.eps * max(1, abs(old_value), abs(new_value), abs(old_objective))
            delta <- updated - blocks[[j]]
            gram_allowance <- 0.5 * gram_error * sum(delta^2)
            sweep_gram_allowance <- sweep_gram_allowance + gram_allowance
            if (new_value - old_value > threshold + gram_allowance) 
                material_artifact <- TRUE
            residual <- residual - drop(prepared$A[[j]] %*% delta)
            blocks[[j]] <- updated
        }
        theta <- unlist(blocks, use.names = FALSE)
        audit <- .sam_audit(prepared, b, theta, lambda, mu, penalty, gamma, tau)
        trace[iteration] <- audit$objective
        trace_gram_allowance[iteration] <- sweep_gram_allowance
        if (iteration > 1L && trace[iteration] > trace[iteration - 1L] + 100 * .Machine$double.eps * 
            max(1, abs(trace[iteration]), abs(trace[iteration - 1L])) + sweep_gram_allowance) 
            material_artifact <- TRUE
        if (!material_artifact && !audit$material_negative_block_improvement && audit$max_relative_block_improvement <= 
            tol && audit$fixed_point <= tol) {
            converged <- TRUE
            break
        }
    }
    audit$material_negative_block_improvement <- audit$material_negative_block_improvement || material_artifact
    audit$iterations <- iteration
    audit$weighted_gram_error <- gram_error
    audit$trace_gram_allowance <- trace_gram_allowance[seq_len(iteration)]
    audit$trace_monotone <- length(trace[seq_len(iteration)]) <= 1L || all(diff(trace[seq_len(iteration)]) <= 
        100 * .Machine$double.eps * pmax(1, abs(trace[seq_len(iteration)[-1L]]), abs(trace[seq_len(iteration)[-iteration]])) + 
            trace_gram_allowance[seq_len(iteration)][-1L])
    size <- vapply(blocks, .additive_norm, numeric(1))
    nonlinear_size <- vapply(blocks, function(z) .additive_norm(z[-1L]), numeric(1))
    states <- ifelse(size == 0, "absent", ifelse(nonlinear_size == 0, "linear", "nonlinear"))
    names(states) <- prepared$predictor_names
    list(theta = theta, intercept = intercept, lambda = lambda, mu = mu, prepared = prepared, audit = audit, 
        converged = converged, iterations = iteration, trace = trace[seq_len(iteration)], states = states, 
        component_norm = size, nonlinear_norm = nonlinear_size, penalty = penalty, gamma = gamma, tau = tau)
}

.sam_validate_matrix <- function(x, name, ncol_expected = NULL) {
    if (!is.matrix(x) || !is.numeric(x) || is.complex(x) || nrow(x) < 1L || ncol(x) < 1L || any(!is.finite(x))) {
        stop(name, " must be a nonempty finite numeric matrix", call. = FALSE)
    }
    if (is.null(colnames(x)) || anyDuplicated(colnames(x))) {
        stop(name, " must have distinct column names", call. = FALSE)
    }
    if (!is.null(ncol_expected) && ncol(x) != ncol_expected) {
        stop(name, " has the wrong number of columns", call. = FALSE)
    }
    x
}

.sam_level <- function(level) {
    if (length(level) != 1L || !is.numeric(level) || is.complex(level) || !is.finite(level) || level <= 
        0 || level >= 1) 
        stop("level must be a finite scalar in (0,1)", call. = FALSE)
    as.numeric(level)
}

.sam_design <- function(prepared, x, active) {
    if (!is.list(prepared) || is.null(prepared$bases) || is.null(prepared$predictor_names)) 
        stop("prepared must be returned by additive_prepare()", call. = FALSE)
    x <- .sam_validate_matrix(as.matrix(x), "x")
    if (!identical(colnames(x), prepared$predictor_names)) 
        stop("x column names and order must match the selection predictors", call. = FALSE)
    p <- ncol(x)
    if (!is.numeric(active) || is.complex(active) || any(!is.finite(active)) || any(active != floor(active)) || 
        any(active < 1L | active > p) || anyDuplicated(active)) 
        stop("active must contain distinct valid integer predictor indices", call. = FALSE)
    active <- as.integer(active)
    blocks <- lapply(active, function(j) .additive_basis_predict(prepared$bases[[j]], x[, j, drop = TRUE]))
    widths <- vapply(blocks, ncol, integer(1))
    groups <- if (!length(active)) 
        list()
    else {
        end <- cumsum(widths) + 1L
        start <- end - widths + 1L
        Map(seq.int, start, end)
    }
    mats <- c(list(`(Intercept)` = rep.int(1, nrow(x))), blocks)
    design <- do.call(cbind, mats)
    colnames(design) <- c("(Intercept)", unlist(lapply(seq_along(active), function(k) {
        j <- active[k]
        paste0(prepared$predictor_names[j], ".", colnames(blocks[[k]]))
    }), use.names = FALSE))
    term_groups <- groups
    names(term_groups) <- prepared$predictor_names[active]
    nonlinear_groups <- lapply(seq_along(groups), function(k) {
        ii <- groups[[k]][-1L]
        as.integer(ii)
    })
    names(nonlinear_groups) <- prepared$predictor_names[active]
    list(X = design, active = active, groups = term_groups, nonlinear_groups = nonlinear_groups, blocks = blocks)
}

.sam_wald <- function(theta, vcov, indices, sigma, label) {
    indices <- as.integer(indices)
    if (!length(indices)) 
        return(NULL)
    b <- theta[indices]
    V <- vcov[indices, indices, drop = FALSE]
    q <- length(indices)
    sv <- svd(V, nu = 0L, nv = 0L)$d
    if (length(sv) != q || any(!is.finite(sv)) || min(sv) <= max(sv) * 100 * .Machine$double.eps) 
        stop("test covariance is numerically singular for ", label, call. = FALSE)
    statistic <- drop(crossprod(b, solve(V, b)))
    p_value <- stats::pchisq(statistic, df = q, lower.tail = FALSE)
    list(name = label, indices = indices, df = q, statistic = statistic, p_value = p_value)
}

.sam_refit <- function(prepared, x, v, active, sigma, level = 0.95) {
    level <- .sam_level(level)
    if (length(sigma) != 1L || !is.numeric(sigma) || is.complex(sigma) || !is.finite(sigma) || sigma <= 
        0) 
        stop("sigma must be a known positive finite scalar", call. = FALSE)
    d <- .sam_design(prepared, x, active)
    v <- .additive_validate_x(v, "v")
    if (length(v) != nrow(d$X)) 
        stop("v length must match nrow(x)", call. = FALSE)
    n <- nrow(d$X)
    k <- ncol(d$X)
    norm_order <- order(-sqrt(colSums(d$X^2)), seq_len(k))
    Xqr <- d$X[, norm_order, drop = FALSE]
    qrx <- qr(Xqr, tol = 1e-10, LAPACK = FALSE)
    if (qrx$rank < k) {
        stop("inference design is rank deficient (rank ", qrx$rank, " of ", k, "); no generalized inverse or ridge is used", 
            call. = FALSE)
    }
    df <- n - qrx$rank
    if (df <= 0L) 
        stop("inference requires positive residual degrees of freedom", call. = FALSE)
    R <- qr.R(qrx)[seq_len(k), seq_len(k), drop = FALSE]
    Rinv <- backsolve(R, diag(k))
    Vpivot <- tcrossprod(Rinv) * sigma^2
    vcov <- matrix(0, k, k, dimnames = list(colnames(d$X), colnames(d$X)))
    pivot <- norm_order[qrx$pivot]
    vcov[pivot, pivot] <- Vpivot
    theta <- numeric(k)
    theta[norm_order] <- as.vector(qr.coef(qrx, v))
    names(theta) <- colnames(d$X)
    residual <- v - drop(d$X %*% theta)
    normal_eq <- crossprod(d$X, residual)
    normal_eq_residual <- max(abs(normal_eq))/max(1, sqrt(sum(d$X^2)) * sqrt(sum(residual^2)))
    singular <- svd(d$X, nu = 0L, nv = 0L)$d
    rcond <- min(singular)/max(singular)
    whole <- lapply(names(d$groups), function(nm) .sam_wald(theta, vcov, d$groups[[nm]], sigma, paste0(nm, 
        ":whole")))
    nonlinear <- lapply(names(d$nonlinear_groups), function(nm) {
        ii <- d$nonlinear_groups[[nm]]
        if (!length(ii)) 
            NULL
        else .sam_wald(theta, vcov, ii, sigma, paste0(nm, ":nonlinear"))
    })
    tests <- Filter(Negate(is.null), c(whole, nonlinear))
    if (length(tests)) {
        raw <- vapply(tests, `[[`, numeric(1), "p_value")
        adjusted <- stats::p.adjust(raw, method = "holm")
        for (i in seq_along(tests)) tests[[i]]$p_holm <- unname(adjusted[i])
    }
    names(tests) <- if (length(tests)) 
        vapply(tests, `[[`, character(1), "name")
    else character(0)
    structure(list(theta = theta, vcov = vcov, B = d$X, active = d$active, term_groups = d$groups, nonlinear_groups = d$nonlinear_groups, 
        tests = tests, test_family = "Holm adjustment across all testable whole-term and nonlinear joint tests", 
        prepared = prepared, x_support = lapply(d$active, function(j) {
            r <- prepared$bases[[j]]$training_range
            list(predictor = prepared$predictor_names[j], training_range = unname(r), inference_range = range(x[, 
                j]), outside_training_range = range(x[, j])[1] < r[1] || range(x[, j])[2] > r[2])
        }), sigma = as.numeric(sigma), level = level, rank = qrx$rank, residual_df = df, qr_pivot = pivot, 
        rcond = rcond, normal_equation_residual = normal_eq_residual, inference_scope = paste("Exact conditional Gaussian tests for the selected fixed finite-basis projection,", 
            "given independent selection and known homoskedastic sigma; they do not automatically test the true underlying function.")), 
        class = "sam_refit")
}

.sam_local_seed <- function(seed, f) {
    if (length(seed) != 1L || !is.numeric(seed) || !is.finite(seed) || seed != floor(seed) || seed < 
        0 || seed > .Machine$integer.max) 
        stop("seed must be one nonnegative integer")
    exists <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
    if (exists) 
        old <- get(".Random.seed", envir = .GlobalEnv)
    on.exit(if (exists) assign(".Random.seed", old, envir = .GlobalEnv) else if (exists(".Random.seed", 
        envir = .GlobalEnv, inherits = FALSE)) rm(".Random.seed", envir = .GlobalEnv))
    set.seed(seed)
    f()
}

.sam_row_partition <- function(n, seed, selection_fraction = 0.5) {
    if (length(n) != 1L || !is.numeric(n) || !is.finite(n) || n < 8 || n != floor(n)) 
        stop("n must be an integer >=8")
    if (length(selection_fraction) != 1L || !is.finite(selection_fraction) || selection_fraction <= 0 || 
        selection_fraction >= 1) 
        stop("selection_fraction must lie in (0,1)")
    k <- floor(n * selection_fraction)
    if (min(k, n - k) < 4) 
        stop("Each partition must contain at least four rows")
    sel <- sort(.sam_local_seed(seed, function() sample.int(n, k)))
    list(selection = sel, inference = setdiff(seq_len(n), sel), seed = seed)
}

.sam_candidate_grid <- function(config) {
    expand <- do.call(rbind, lapply(config$curvature_fraction, function(mu) data.frame(space = "spline", 
        curvature_fraction = mu, lambda_fraction = config$lambda_fraction)))
    if (isTRUE(config$linear_candidate)) 
        expand <- rbind(expand, data.frame(space = "linear", curvature_fraction = NA_real_, lambda_fraction = config$lambda_fraction))
    expand$id <- seq_len(nrow(expand))
    expand
}

# Compare starts only within one candidate. Even identical inputs can follow
# different numerical paths at the transition from residual to Gram updates.
.sam_reuse_zero <- function(prepared, warm, fit) {
    if (!isTRUE(fit$converged) || (!is.null(warm) && any(warm != 0))) return(FALSE)
    cache <- prepared$solver_cache
    if (identical(fit$solver$engine, "reference")) return(TRUE)
    if (!is.environment(cache) || is.null(cache$fits)) return(FALSE)
    if (identical(fit$solver$engine, "residual") &&
        .sam_solver_plan(prepared, cache, "auto", .sam_cache_limit)$engine != "residual")
        return(FALSE)
    # The planner estimates cost per requested start. Preserve its original
    # schedule. Only the diagnostics count actual sweeps and rescue work.
    cache$fits <- cache$fits + 1
    cache$sweeps <- cache$sweeps + fit$iterations
    TRUE
}

.sam_selection_path <- function(x, y, newx, penalty, config) {
    center <- mean(y)
    response_scale <- sqrt(mean((y - center)^2))
    if (!is.finite(response_scale) || response_scale <= 0) 
        stop("Selection response has zero or nonfinite variance")
    ys <- (y - center)/response_scale
    prep <- .additive_prepare(x, interior = config$interior)
    linear <- if (isTRUE(config$linear_candidate)) .additive_prepare(x, interior = 0L)
    score <- lapply(prep$A, function(a) drop(crossprod(a, ys/sqrt(length(y)))))
    score_size <- vapply(score, .additive_norm, numeric(1))
    # The margin keeps every component at zero at the path head on every platform.
    lambda_head <- max(score_size) * (1 + 1e-12)
    if (lambda_head <= 0) 
        stop("All selection scores are zero")
    for (i in seq_len(60L)) {
        if (all(vapply(score_size, function(s) .sam_radial_global(s, lambda_head, "twin.b", config$gamma, 
            config$tau) == 0, logical(1)))) 
            break
        lambda_head <- lambda_head * 2
    }
    if (!is.finite(lambda_head) || i == 60L) 
        stop("Could not bracket zero-block path head")
    mu_head <- max(vapply(seq_along(score), function(j) {
        pos <- which(prep$s[[j]] > 0)
        if (length(pos)) .additive_norm(score[[j]][pos]/sqrt(prep$s[[j]][pos])) else 0
    }, numeric(1)))
    grid <- .sam_candidate_grid(config)
    starts_per_candidate <- if (penalty == "lasso") 1L else 2L
    prep$solver_reuse <- starts_per_candidate * sum(grid$space == "spline")
    if (!is.null(linear)) linear$solver_reuse <- starts_per_candidate * sum(grid$space == "linear")
    # Cross-products belong to this training path, not the returned fit object.
    on.exit({ .sam_clear_cache(prep); .sam_clear_cache(linear) }, add = TRUE)
    fits <- vector("list", nrow(grid))
    # Allocate the diagnostic columns once for this training sample.
    nstarts <- nrow(grid) * starts_per_candidate
    converged <- coordinate_converged <- rescue_attempted <- logical(nstarts)
    objective <- fixed_point <- relative_gap <- block_improvement <- rep(NA_real_, nstarts)
    iterations <- rep(NA_integer_, nstarts)
    ssnal_iterations <- newton_iterations <- rescue_sweeps <- integer(nstarts)
    rescue_status <- rescue_error <- error <- character(nstarts)
    reused_from <- rep(NA_character_, nstarts)
    run <- function(start) tryCatch(.sam_fit(pp, ys, lam, mu, penalty = penalty,
        gamma = config$gamma, tau = config$tau, start = start, tol = config$tol, maxit = config$maxit,
        maxit_rescue = if (is.null(config$maxit_rescue)) 0L else config$maxit_rescue),
        error = function(e) list(converged = FALSE, error = conditionMessage(e)))
    previous_space <- NULL
    previous_mu <- NULL
    warm <- NULL
    for (k in seq_len(nrow(grid))) {
        pp <- if (grid$space[k] == "linear") 
            linear
        else prep
        mu <- if (grid$space[k] == "linear") 
            0
        else grid$curvature_fraction[k] * mu_head
        lam <- grid$lambda_fraction[k] * lambda_head
        if (!identical(previous_space, grid$space[k]) || !identical(previous_mu, mu)) 
            warm <- NULL
        attempts <- list(warm = run(warm))
        reuse <- starts_per_candidate == 2L && .sam_reuse_zero(pp, warm, attempts$warm)
        if (starts_per_candidate == 2L)
            attempts$zero <- if (reuse) attempts$warm else run(NULL)
        eligible <- which(vapply(attempts, function(f) isTRUE(f$converged), logical(1)))
        if (length(eligible)) {
            best <- eligible[which.min(vapply(attempts[eligible], function(f) f$audit$objective, numeric(1)))]
            fits[[k]] <- attempts[[best]]
            warm <- fits[[k]]$theta
        }
        else warm <- NULL
        for (h in seq_along(attempts)) {
            f <- attempts[[h]]
            i <- (k - 1L) * starts_per_candidate + h
            converged[i] <- isTRUE(f$converged)
            if (!is.null(f$audit)) {
                objective[i] <- f$audit$objective
                fixed_point[i] <- f$audit$fixed_point
                if (!is.null(f$audit$relative_gap)) relative_gap[i] <- f$audit$relative_gap
                if (!is.null(f$audit$max_relative_block_improvement))
                    block_improvement[i] <- f$audit$max_relative_block_improvement
            }
            if (reuse && h == 2L) {
                reused_from[i] <- "warm"
                iterations[i] <- 0L
                coordinate_converged[i] <- NA
                rescue_status[i] <- "reused"
                next
            }
            if (!is.null(f$iterations)) iterations[i] <- f$iterations
            coordinate_converged[i] <- isTRUE(f$solver$coordinate_converged)
            rescue <- f$solver$rescue
            rescue_attempted[i] <- isTRUE(rescue$attempted)
            if (!is.null(rescue$iterations)) ssnal_iterations[i] <- rescue$iterations
            if (!is.null(rescue$newton_iterations)) newton_iterations[i] <- rescue$newton_iterations
            if (!is.null(rescue$sweeps)) rescue_sweeps[i] <- rescue$sweeps
            rescue_status[i] <- if (is.null(rescue$status)) "fit_error" else rescue$status
            if (!is.null(rescue$error)) rescue_error[i] <- rescue$error
            if (!is.null(f$error)) error[i] <- f$error
        }
        previous_space <- grid$space[k]
        previous_mu <- mu
    }
    predictions <- vapply(fits, function(f) if (is.null(f)) 
        rep(NA_real_, nrow(newx))
    else .additive_predict(f, newx) * response_scale + center, numeric(nrow(newx)))
    ledger <- data.frame(candidate = rep(seq_len(nrow(grid)), each = starts_per_candidate),
        start = rep(names(attempts), nrow(grid)), converged, objective, fixed_point,
        relative_gap, block_improvement, iterations, coordinate_converged, rescue_attempted,
        ssnal_iterations, newton_iterations, rescue_sweeps, rescue_status, rescue_error,
        error, reused_from, stringsAsFactors = FALSE)
    list(predictions = predictions, fits = fits, grid = grid, ledger = ledger, prepared = prep,
        center = center, response_scale = response_scale, lambda_head = lambda_head, mu_head = mu_head,
        basis_reduction = prep$basis_reduction)
}

.additive_empty_reduction <- function() data.frame(fold = numeric(0), predictor = character(0),
    interior_requested = integer(0), interior_quantile_knots = integer(0), interior_used = integer(0),
    reason = character(0), stringsAsFactors = FALSE)

.sam_select <- function(x, u, foldid, penalty = c("lasso", "mcp", "twin.b"), config = .sam_config()) {
    penalty <- match.arg(penalty)
    x <- .sam_validate_matrix(as.matrix(x), "selection x")
    u <- .additive_validate_x(u, "selection response")
    if (length(u) != nrow(x)) 
        stop("Selection response length mismatch")
    if (!is.numeric(foldid) || length(foldid) != length(u) || any(!is.finite(foldid)) || any(foldid != 
        floor(foldid))) 
        stop("foldid must be finite integer identifiers")
    folds <- sort(unique(foldid))
    if (length(folds) < 2) 
        stop("At least two selection folds are required")
    if (any(table(foldid) < 2)) 
        stop("Each validation fold needs at least two rows")
    grid <- .sam_candidate_grid(config)
    oof <- matrix(NA_real_, nrow(x), nrow(grid))
    ledger <- list()
    fold_errors <- character()
    reductions <- list()
    knots <- list()
    knots_of <- function(fold, prepared) data.frame(fold = as.numeric(fold), predictor = prepared$predictor_names,
        interior_used = vapply(prepared$bases, function(b) as.integer(b$interior_used), integer(1)),
        reduced = vapply(prepared$bases, function(b) !is.null(b$basis_reduction), logical(1)),
        stringsAsFactors = FALSE)
    preparation_row <- function(fold, message) data.frame(fold = as.numeric(fold),
        candidate = NA_integer_, start = "preparation", converged = FALSE,
        objective = NA_real_, fixed_point = NA_real_, relative_gap = NA_real_,
        block_improvement = NA_real_, iterations = NA_integer_, error = message,
        coordinate_converged = FALSE, rescue_attempted = FALSE, ssnal_iterations = 0L,
        newton_iterations = 0L, rescue_sweeps = 0L,
        rescue_status = "preparation", rescue_error = "", reused_from = NA_character_,
        stringsAsFactors = FALSE)
    for (k in seq_along(folds)) {
        va <- which(foldid == folds[k])
        tr <- which(foldid != folds[k])
        path <- tryCatch(.sam_selection_path(x[tr, , drop = FALSE], u[tr],
            x[va, , drop = FALSE], penalty, config), error = function(e) e)
        if (inherits(path, "error")) {
            message <- conditionMessage(path)
            fold_errors[as.character(folds[k])] <- message
            ledger[[k]] <- preparation_row(folds[k], message)
            next
        }
        oof[va, ] <- path$predictions
        ledger[[k]] <- cbind(fold = folds[k], path$ledger)
        if (nrow(path$basis_reduction)) 
            reductions[[length(reductions) + 1L]] <- cbind(fold = as.numeric(folds[k]), path$basis_reduction)
        knots[[length(knots) + 1L]] <- knots_of(folds[k], path$prepared)
    }
    full <- tryCatch(.sam_selection_path(x, u, x, penalty, config), error = function(e) e)
    full_error <- NULL
    if (inherits(full, "error")) {
        full_error <- conditionMessage(full)
        ledger[[length(folds) + 1L]] <- preparation_row(0L, full_error)
        full <- NULL
    } else {
        ledger[[length(folds) + 1L]] <- cbind(fold = 0L, full$ledger)
        if (nrow(full$basis_reduction)) 
            reductions[[length(reductions) + 1L]] <- cbind(fold = 0, full$basis_reduction)
        knots[[length(knots) + 1L]] <- knots_of(0, full$prepared)
    }
    basis_reduction <- if (length(reductions)) do.call(rbind, reductions) else .additive_empty_reduction()
    basis_knots <- if (length(knots)) do.call(rbind, knots) else NULL
    rownames(basis_knots) <- NULL
    full_fits <- if (is.null(full)) vector("list", nrow(grid)) else full$fits
    valid <- if (is.null(full)) rep(FALSE, nrow(grid)) else
        vapply(full_fits, function(f) !is.null(f) && isTRUE(f$converged), logical(1)) &
            colSums(!is.finite(oof)) == 0
    losses <- colMeans((oof - u)^2)
    valid <- valid & is.finite(losses)
    if (!any(valid)) {
        ledger_table <- do.call(rbind, ledger)
        preparation_errors <- c(if (length(fold_errors)) paste0("fold ", names(fold_errors),
            ": ", unname(fold_errors)), if (!is.null(full_error)) paste0("full fit: ", full_error))
        candidate_errors <- vapply(seq_len(nrow(grid)), function(j) {
            rows <- ledger_table[which(ledger_table$candidate == j), , drop = FALSE]
            detail <- unique(rows$error[nzchar(rows$error)])
            if (length(preparation_errors)) paste(preparation_errors, collapse = "; ") else if (length(detail)) paste(detail, collapse = "; ") else if (nrow(rows) && any(!rows$converged))
                "no solver start converged for this candidate" else
                "candidate predictions or pooled loss were nonfinite"
        }, character(1))
        candidate_grid <- grid
        candidate_grid$cv_mse <- losses
        candidate_grid$eligible <- valid
        candidate_grid$error <- candidate_errors
        stop(structure(list(message = "No numerically eligible tuning candidate",
            call = NULL, candidates = candidate_grid, ledger = ledger_table,
            candidate_errors = stats::setNames(candidate_errors, grid$id),
            foldid = foldid, oof = oof, fold_errors = fold_errors,
            full_error = full_error, basis_reduction = basis_reduction, basis_knots = basis_knots),
            class = c("sparsenal_additive_selection_error", "error", "condition")))
    }
    eligible <- which(valid)
    best <- eligible[which.min(losses[eligible])]
    selected <- full$fits[[best]]
    active <- which(selected$states != "absent")
    list(penalty = penalty, fit = selected, active = active, prepared = full$prepared, center = full$center, 
        response_scale = full$response_scale, selected = best, grid = cbind(full$grid, cv_mse = losses, 
            eligible = valid), foldid = foldid, oof = oof, ledger = do.call(rbind, ledger), lambda_head = full$lambda_head, 
        mu_head = full$mu_head, config = config, basis_reduction = basis_reduction, basis_knots = basis_knots,
        scope = "Selection uses only the supplied x/u and fold identifiers")
}

.sam_validate_interior_grid <- function(interior_grid) {
    if (!is.numeric(interior_grid) || is.complex(interior_grid) || !is.null(dim(interior_grid)) || length(interior_grid) < 
        1L || any(!is.finite(interior_grid)) || any(interior_grid < 0) || any(interior_grid != floor(interior_grid)) || 
        any(interior_grid > .Machine$integer.max)) {
        stop("interior_grid must be a nonempty vector of finite nonnegative integers", call. = FALSE)
    }
    interior_grid <- as.integer(interior_grid)
    if (anyDuplicated(interior_grid)) {
        stop("interior_grid must not contain duplicates", call. = FALSE)
    }
    sort(interior_grid)
}

.sam_select_basis <- function(x, u, foldid, penalty = c("lasso", "mcp", "twin.b"), interior_grid = c(3L, 
    7L, 15L), config = .sam_config()) {
    penalty <- match.arg(penalty)
    interior_grid <- .sam_validate_interior_grid(interior_grid)
    if (!is.list(config)) 
        stop("config must be a list", call. = FALSE)
    by_dimension <- vector("list", length(interior_grid))
    names(by_dimension) <- as.character(interior_grid)
    errors <- stats::setNames(rep(NA_character_, length(interior_grid)), names(by_dimension))
    elapsed <- stats::setNames(rep(NA_real_, length(interior_grid)), names(by_dimension))
    candidate_tables <- vector("list", length(interior_grid))
    failure_ledgers <- vector("list", length(interior_grid))
    reductions <- vector("list", length(interior_grid))
    knot_tables <- vector("list", length(interior_grid))
    status <- stats::setNames(rep("eligible", length(interior_grid)), names(by_dimension))
    details <- stats::setNames(rep("", length(interior_grid)), names(by_dimension))
    for (k in seq_along(interior_grid)) {
        basis_size <- interior_grid[k]
        dimension_config <- config
        dimension_config$interior <- basis_size
        started <- proc.time()[["elapsed"]]
        result <- tryCatch(.sam_select(x, u, foldid, penalty = penalty, config = dimension_config), error = function(e) e)
        elapsed[k] <- proc.time()[["elapsed"]] - started
        if (inherits(result, "error")) {
            errors[k] <- conditionMessage(result)
            status[k] <- "not_evaluated"
            if (inherits(result, "sparsenal_additive_selection_error")) {
                if (NROW(result$basis_reduction)) 
                  reductions[[k]] <- cbind(basis_size = basis_size, result$basis_reduction)
                if (NROW(result$basis_knots)) 
                  knot_tables[[k]] <- cbind(basis_size = basis_size, result$basis_knots)
                preparation <- c(if (length(result$fold_errors)) paste0("fold ", names(result$fold_errors), 
                  ": ", unname(result$fold_errors)), if (!is.null(result$full_error)) paste0("full fit: ", 
                  result$full_error))
                if (length(preparation)) 
                  details[k] <- paste(preparation, collapse = "; ")
                # Every sample was prepared and every candidate fitted, but
                # none was eligible; otherwise some preparation failed.
                status[k] <- if (length(preparation)) "not_evaluated" else "no_eligible_candidate"
                failed_candidates <- result$candidates
                failed_candidates$basis_size <- basis_size
                failed_candidates$candidate <- failed_candidates$id
                failed_candidates$id <- NULL
                failed_candidates$selected_within_basis <- FALSE
                candidate_tables[[k]] <- failed_candidates[, c("basis_size", "candidate", "cv_mse",
                    "eligible", "selected_within_basis", "error"), drop = FALSE]
                failure_ledgers[[k]] <- cbind(basis_size = basis_size, result$ledger)
            } else {
                candidate_tables[[k]] <- data.frame(basis_size = basis_size, candidate = NA_integer_,
                    cv_mse = NA_real_, eligible = FALSE, selected_within_basis = FALSE,
                    error = errors[k], stringsAsFactors = FALSE)
            }
        }
        else {
            by_dimension[[k]] <- result
            if (NROW(result$basis_reduction)) 
                reductions[[k]] <- cbind(basis_size = basis_size, result$basis_reduction)
            if (NROW(result$basis_knots)) 
                knot_tables[[k]] <- cbind(basis_size = basis_size, result$basis_knots)
            g <- result$grid
            candidate_tables[[k]] <- data.frame(basis_size = basis_size, candidate = seq_len(nrow(g)), 
                cv_mse = g$cv_mse, eligible = g$eligible, selected_within_basis = seq_len(nrow(g)) == 
                  result$selected, error = "", stringsAsFactors = FALSE)
        }
    }
    candidates <- do.call(rbind, candidate_tables)
    rownames(candidates) <- NULL
    ledger <- lapply(seq_along(by_dimension), function(k) {
        z <- by_dimension[[k]]
        if (is.null(z)) {
            if (!is.null(failure_ledgers[[k]])) return(failure_ledgers[[k]])
            return(data.frame(basis_size = interior_grid[k], fold = NA_real_, candidate = NA_integer_, 
                start = NA_character_, converged = FALSE, objective = NA_real_, fixed_point = NA_real_, 
                relative_gap = NA_real_, block_improvement = NA_real_, iterations = NA_integer_, error = errors[k], 
                coordinate_converged = FALSE, rescue_attempted = FALSE, ssnal_iterations = 0L,
                newton_iterations = 0L, rescue_sweeps = 0L,
                rescue_status = "preparation", rescue_error = "", reused_from = NA_character_,
                stringsAsFactors = FALSE))
        }
        cbind(basis_size = interior_grid[k], z$ledger)
    })
    ledger <- do.call(rbind, ledger)
    rownames(ledger) <- NULL
    basis_reduction <- do.call(rbind, reductions[!vapply(reductions, is.null, logical(1))])
    if (is.null(basis_reduction)) 
        basis_reduction <- cbind(basis_size = integer(0), .additive_empty_reduction())
    rownames(basis_reduction) <- NULL
    basis_knots <- do.call(rbind, knot_tables[!vapply(knot_tables, is.null, logical(1))])
    if (!is.null(basis_knots)) rownames(basis_knots) <- NULL
    # status: "eligible" (some candidate usable), "no_eligible_candidate" (every
    # sample prepared and every candidate fitted, none usable), or
    # "not_evaluated" (preparation failed in some sample, or another error).
    capacity_status <- data.frame(basis_size = interior_grid, status = unname(status),
        evaluated = unname(status != "not_evaluated"), eligible = unname(status == "eligible"),
        error = ifelse(is.na(errors), "", ifelse(nzchar(details), paste0(errors, " (", details, ")"), errors)),
        stringsAsFactors = FALSE)
    rownames(capacity_status) <- NULL
    usable <- which(candidates$eligible & is.finite(candidates$cv_mse))
    if (!length(usable)) {
        errors_text <- paste(names(errors), ifelse(is.na(errors), "no candidates", errors), sep = ": ", 
            collapse = "; ")
        stop(structure(list(message = paste0("No eligible candidate across the requested basis sizes (",
            errors_text, ")"), call = NULL, candidates = candidates, ledger = ledger,
            basis_errors = errors, candidate_errors = candidates$error,
            basis_reduction = basis_reduction, basis_knots = basis_knots, capacity_status = capacity_status),
            class = c("sparsenal_additive_selection_error", "error", "condition")))
    }
    selected_row <- usable[which.min(candidates$cv_mse[usable])]
    selected_size <- candidates$basis_size[selected_row]
    selection <- by_dimension[[as.character(selected_size)]]
    selection$basis_selection <- list(selected_basis_size = selected_size, selected_candidate = candidates$candidate[selected_row], 
        candidates = candidates, dimensions = by_dimension, errors = errors, elapsed_seconds = elapsed, 
        fit_attempts = stats::setNames(vapply(seq_along(by_dimension), function(j) {
            z <- by_dimension[[j]]
            attempts <- if (is.null(z)) failure_ledgers[[j]] else z$ledger
            if (!is.null(attempts)) return(sum(!is.na(attempts$candidate) & is.na(attempts$reused_from)))
            NA_integer_
        }, integer(1)), names(by_dimension)), ledger = ledger, interior_grid = interior_grid, rule = paste("Global minimum pooled selection-fold MSE over all eligible", 
            "basis-size and lambda/mu candidates; exact ties favor smaller", "basis size, then the existing candidate order."), 
        scope = "Uses only x, u, foldid, and training-fold spline preprocessing")
    selection$selected_basis_size <- selected_size
    selection$basis_candidates <- candidates
    selection$basis_dimensions <- by_dimension
    selection$basis_errors <- errors
    selection$basis_reduction <- basis_reduction
    selection$basis_knots <- basis_knots
    selection$capacity_status <- capacity_status
    selection$basis_elapsed_seconds <- elapsed
    selection$basis_fit_attempts <- selection$basis_selection$fit_attempts
    selection$basis_ledger <- selection$basis_selection$ledger
    selection$basis_fixed_3_baseline <- by_dimension[["3"]]
    selection$basis_total_fit_attempts <- sum(selection$basis_fit_attempts, na.rm = TRUE)
    selection
}

.sam_row_f <- function(theta, vcov_unit, sigma2, residual_df, indices, label) {
    indices <- as.integer(indices)
    if (!length(indices)) 
        return(NULL)
    q <- length(indices)
    V <- vcov_unit[indices, indices, drop = FALSE]
    sv <- svd(V, nu = 0L, nv = 0L)$d
    if (length(sv) != q || any(!is.finite(sv)) || min(sv) <= max(sv) * 100 * .Machine$double.eps) {
        stop("test covariance is numerically singular for ", label, call. = FALSE)
    }
    if (!is.finite(sigma2) || sigma2 <= 0) 
        stop("residual variance estimate is zero or nonfinite", call. = FALSE)
    statistic <- drop(crossprod(theta[indices], solve(V, theta[indices])))/(q * sigma2)
    p_value <- stats::pf(statistic, df1 = q, df2 = residual_df, lower.tail = FALSE)
    list(name = label, indices = indices, df1 = q, df2 = residual_df, statistic = statistic, p_value = p_value)
}

.sam_row_refit <- function(prepared, x, v, active, level = 0.95) {
    level <- .sam_level(level)
    d <- .sam_design(prepared, x, active)
    v <- .additive_validate_x(v, "v")
    if (length(v) != nrow(d$X)) 
        stop("v length must match nrow(x)", call. = FALSE)
    n <- nrow(d$X)
    k <- ncol(d$X)
    df <- n - k
    if (df <= 0L) 
        stop("inference requires positive residual degrees of freedom", call. = FALSE)
    geometry <- .sam_refit(prepared, x, v, active, sigma = 1, level = level)
    theta <- geometry$theta
    residual <- v - drop(d$X %*% theta)
    rss <- sum(residual^2)
    if (!is.finite(rss) || rss <= 0) 
        stop("residual sum of squares must be positive and finite", call. = FALSE)
    sigma2 <- rss/df
    vcov_unit <- geometry$vcov
    vcov <- sigma2 * vcov_unit
    whole <- lapply(names(d$groups), function(nm) .sam_row_f(theta, vcov_unit, sigma2, df, d$groups[[nm]], 
        paste0(nm, ":whole")))
    nonlinear <- lapply(names(d$nonlinear_groups), function(nm) {
        ii <- d$nonlinear_groups[[nm]]
        if (!length(ii)) 
            NULL
        else .sam_row_f(theta, vcov_unit, sigma2, df, ii, paste0(nm, ":nonlinear"))
    })
    tests <- Filter(Negate(is.null), c(whole, nonlinear))
    if (length(tests)) {
        adjusted <- stats::p.adjust(vapply(tests, `[[`, numeric(1), "p_value"), method = "holm")
        for (i in seq_along(tests)) tests[[i]]$p_holm <- unname(adjusted[i])
    }
    names(tests) <- if (length(tests)) 
        vapply(tests, `[[`, character(1), "name")
    else character(0)
    structure(list(theta = theta, vcov = vcov, vcov_unit = vcov_unit, B = d$X, active = d$active, term_groups = d$groups, 
        nonlinear_groups = d$nonlinear_groups, tests = tests, test_family = "Holm adjustment across whole-term and nonlinear projection-null F tests", 
        prepared = prepared, x_support = geometry$x_support, sigma_hat = sqrt(sigma2), sigma2_hat = sigma2, 
        rss = rss, level = level, rank = k, residual_df = df, qr_pivot = geometry$qr_pivot, rcond = geometry$rcond, 
        normal_equation_residual = geometry$normal_equation_residual, inference_scope = paste("Conditional on the independent selection data and fixed refit design,", 
            "inference targets the least-squares projection of the held-out Gaussian mean onto B.", "Unknown-variance t/F intervals and tests are exact when the mean lies in span(B),", 
            "and conservative for this projection under arbitrary Gaussian mean misspecification.")), 
        class = "sam_row_refit")
}

.sam_row_level <- function(refit, level) {
    if (!inherits(refit, "sam_row_refit")) 
        stop("refit must be returned by sam_row_refit()", call. = FALSE)
    .sam_level(level)
}

.sam_projection_critical_values <- function(dimension, level = 0.95, n_components = 1L, residual_df = NULL) {
    level <- .sam_level(level)
    valid_dim <- function(z, name) {
        if (length(z) != 1L || !is.numeric(z) || is.complex(z) || !is.finite(z) || z < 1 || z != floor(z)) 
            stop(name, " must be a positive integer", call. = FALSE)
        as.integer(z)
    }
    d <- valid_dim(dimension, "dimension")
    m <- valid_dim(n_components, "n_components")
    if (!is.null(residual_df)) {
        nu <- valid_dim(residual_df, "residual_df")
        f_critical <- sqrt(d * stats::qf(1 - (1 - level)/m, d, nu))
    }
    else f_critical <- NULL
    list(level = level, dimension = d, n_components = m, known_sigma_critical = sqrt(stats::qchisq(1 - 
        (1 - level)/m, d)), unknown_sigma_critical = f_critical, adjustment = if (m == 1L) "none" else "Bonferroni across component ellipsoids")
}

.sam_row_linear_contrast <- function(refit, L, level = refit$level, simultaneous = FALSE) {
    level <- .sam_row_level(refit, level)
    if (!is.numeric(L) || is.complex(L) || any(!is.finite(L))) 
        stop("L must be finite and numeric", call. = FALSE)
    if (is.null(dim(L))) 
        L <- matrix(L, nrow = 1L)
    if (!is.matrix(L) || ncol(L) != length(refit$theta) || nrow(L) < 1L || any(!is.finite(L))) 
        stop("L must be a finite matrix with one column per coefficient", call. = FALSE)
    estimate <- drop(L %*% refit$theta)
    LV <- L %*% refit$vcov_unit
    se_unit <- sqrt(pmax(0, rowSums(LV * L)))
    se <- refit$sigma_hat * se_unit
    nu <- refit$residual_df
    if (isTRUE(simultaneous)) {
        rankL <- qr(L, tol = 1e-10)$rank
        critical <- if (rankL == 0L) 
            0
        else sqrt(rankL * stats::qf(level, df1 = rankL, df2 = nu))
        scope <- paste0("all contrasts in the row space of L (rank ", rankL, "); exact under correct specification, conservative for projection")
    }
    else {
        critical <- stats::qt((1 + level)/2, df = nu)
        scope <- "pointwise projection contrast"
    }
    z <- rep(NA_real_, length(se))
    ok <- se > 0
    z[ok] <- estimate[ok]/se[ok]
    p <- rep(NA_real_, length(se))
    p[ok] <- 2 * stats::pt(-abs(z[ok]), df = nu)
    list(estimate = estimate, se = se, low = estimate - critical * se, high = estimate + critical * se, 
        level = level, simultaneous = isTRUE(simultaneous), critical_value = critical, pointwise_level = if (isTRUE(simultaneous)) NULL else level, 
        band_level = if (isTRUE(simultaneous)) level else NULL, residual_df = nu, simultaneous_scope = scope, 
        t = z, p_value = p, deterministic = !ok, L = L)
}

.sam_row_component <- function(refit, predictor, values, level = refit$level, simultaneous = TRUE) {
    level <- .sam_row_level(refit, level)
    if (length(predictor) != 1L || !predictor %in% names(refit$term_groups)) 
        stop("predictor must name an active predictor", call. = FALSE)
    values <- .additive_validate_x(values, "values")
    j <- match(predictor, refit$prepared$predictor_names)
    basis <- .additive_basis_predict(refit$prepared$bases[[j]], values)
    ii <- refit$term_groups[[predictor]]
    L <- matrix(0, nrow(basis), length(refit$theta))
    L[, ii] <- basis
    ans <- .sam_row_linear_contrast(refit, L, level, simultaneous = FALSE)
    ans$pointwise_level <- level
    ans$simultaneous <- FALSE
    if (isTRUE(simultaneous)) {
        d <- length(ii)
        nu <- refit$residual_df
        crit <- .sam_projection_critical_values(d, level, residual_df = nu)$unknown_sigma_critical
        q <- length(refit$theta)
        full_crit <- sqrt(q * stats::qf(level, df1 = q, df2 = nu))
        ans$simultaneous_low <- ans$estimate - crit * ans$se
        ans$simultaneous_high <- ans$estimate + crit * ans$se
        ans$simultaneous_critical_value <- crit
        ans$simultaneous <- TRUE
        ans$band_level <- level
        ans$full_q_simultaneous_low <- ans$estimate - full_crit * ans$se
        ans$full_q_simultaneous_high <- ans$estimate + full_crit * ans$se
        ans$full_q_simultaneous_critical_value <- full_crit
        ans$simultaneous_scope <- paste("this predictor's entire fixed-basis component curve;", "jointly across active component curves by Bonferroni when combined with sam_row_components()")
    }
    range <- refit$prepared$bases[[j]]$training_range
    ans$predictor <- predictor
    ans$values <- values
    ans$outside_training_range <- values < range[1] | values > range[2]
    ans$training_range <- unname(range)
    ans$L <- L
    ans
}

.sam_row_components <- function(refit, values, level = refit$level) {
    level <- .sam_row_level(refit, level)
    if (!is.list(values)) 
        stop("values must be a named list with one vector per active predictor", call. = FALSE)
    m <- length(refit$term_groups)
    if (m == 0L && length(values) == 0L) 
        return(list(level = level, component_level = NULL, components = list(), full_q_critical_value = sqrt(length(refit$theta) * 
            stats::qf(level, length(refit$theta), refit$residual_df)), family = "empty component family"))
    if (is.null(names(values)) || anyDuplicated(names(values)) || length(values) != m || !setequal(names(values), 
        names(refit$term_groups))) 
        stop("values must be a named list with one vector per active predictor", call. = FALSE)
    component_level <- 1 - (1 - level)/m
    ans <- lapply(names(refit$term_groups), function(nm) .sam_row_component(refit, nm, values[[nm]], 
        level = level, simultaneous = TRUE))
    names(ans) <- names(refit$term_groups)
    full_q_critical <- sqrt(length(refit$theta) * stats::qf(level, length(refit$theta), refit$residual_df))
    band_critical <- vapply(names(ans), function(nm) {
        d <- length(refit$term_groups[[nm]])
        .sam_projection_critical_values(d, component_level, residual_df = refit$residual_df)$unknown_sigma_critical
    }, numeric(1))
    for (nm in names(ans)) {
        ans[[nm]]$band_level <- component_level
        ans[[nm]]$simultaneous_critical_value <- band_critical[[nm]]
        ans[[nm]]$simultaneous_low <- ans[[nm]]$estimate - band_critical[[nm]] * ans[[nm]]$se
        ans[[nm]]$simultaneous_high <- ans[[nm]]$estimate + band_critical[[nm]] * ans[[nm]]$se
        ans[[nm]]$full_q_simultaneous_low <- ans[[nm]]$estimate - full_q_critical * ans[[nm]]$se
        ans[[nm]]$full_q_simultaneous_high <- ans[[nm]]$estimate + full_q_critical * ans[[nm]]$se
        ans[[nm]]$full_q_simultaneous_critical_value <- full_q_critical
    }
    list(level = level, component_level = component_level, components = ans, full_q_critical_value = full_q_critical, 
        family = paste("Bonferroni simultaneous bands for every active component's", "entire fixed-basis curve; no coverage claim for intercept or arbitrary cross-component contrasts"))
}

.sam_row_contrast <- function(refit, predictor, from, to, level = refit$level) {
    level <- .sam_row_level(refit, level)
    if (length(predictor) != 1L || !predictor %in% names(refit$term_groups)) 
        stop("predictor must name an active predictor", call. = FALSE)
    if (length(from) != 1L || length(to) != 1L || !is.numeric(from) || !is.numeric(to) || is.complex(from) || 
        is.complex(to) || !is.finite(from) || !is.finite(to)) 
        stop("from and to must be finite scalar predictor values", call. = FALSE)
    j <- match(predictor, refit$prepared$predictor_names)
    basis <- .additive_basis_predict(refit$prepared$bases[[j]], c(from, to))
    ii <- refit$term_groups[[predictor]]
    L <- matrix(0, 1L, length(refit$theta))
    L[1L, ii] <- basis[2L, ] - basis[1L, ]
    ans <- .sam_row_linear_contrast(refit, L, level = level)
    ans$predictor <- predictor
    ans$from <- from
    ans$to <- to
    r <- refit$prepared$bases[[j]]$training_range
    ans$outside_training_range <- c(from, to) < r[1] | c(from, to) > r[2]
    ans$training_range <- unname(r)
    ans
}

.sam_capacity_foldid <- function(sweep, dimensions, n) {
    foldid <- sweep$foldid
    if (is.null(foldid)) 
        foldid <- sweep$selection.foldid
    if (is.null(foldid) && is.list(sweep$selection)) {
        foldid <- sweep$selection$foldid
    }
    if (is.null(foldid)) {
        available <- Filter(Negate(is.null), dimensions)
        if (length(available)) 
            foldid <- available[[1L]]$foldid
    }
    if (!is.numeric(foldid) || is.complex(foldid) || !is.null(dim(foldid)) || length(foldid) != n || 
        any(!is.finite(foldid)) || any(foldid != floor(foldid))) {
        stop("sweep must retain finite integer selection fold identifiers matching u", call. = FALSE)
    }
    foldid <- as.numeric(foldid)
    folds <- sort(unique(foldid))
    counts <- tabulate(match(foldid, folds), nbins = length(folds))
    if (length(folds) < 2L || any(counts < 2L)) {
        stop("selection fold identifiers must define at least two folds of size >= 2", call. = FALSE)
    }
    for (z in dimensions) {
        if (is.null(z)) 
            next
        if (!is.numeric(z$foldid) || length(z$foldid) != n || !identical(as.numeric(z$foldid), foldid)) {
            stop("basis dimensions do not share the sweep selection fold identifiers", call. = FALSE)
        }
    }
    list(foldid = foldid, folds = folds, counts = counts, weights = counts/n)
}

.sam_capacity_rule_scale <- function(values, weights) {
    if (length(values) < 2L || length(values) != length(weights) || any(!is.finite(values)) || any(!is.finite(weights)) || 
        any(weights <= 0)) 
        return(NA_real_)
    center <- sum(weights * values)
    sqrt(sum(weights * (values - center)^2)/(length(values) - 1L))
}

.sam_choose_capacity <- function(sweep, u, rule = c("minimum", "one_se", "paired_one_se")) {
    rule <- match.arg(rule)
    if (!is.list(sweep) || !is.list(sweep$basis_dimensions) || !length(sweep$basis_dimensions)) {
        stop("sweep must be a sam_select_basis() result with basis_dimensions", call. = FALSE)
    }
    if (!is.numeric(u) || is.complex(u) || !is.null(dim(u)) || !length(u) || any(!is.finite(u))) {
        stop("u must be a nonempty finite numeric selection response", call. = FALSE)
    }
    u <- as.numeric(u)
    dimensions <- sweep$basis_dimensions
    names_dimensions <- names(dimensions)
    if (is.null(names_dimensions) || any(!nzchar(names_dimensions)) || anyDuplicated(names_dimensions) || 
        any(!grepl("^[0-9]+$", names_dimensions))) {
        stop("basis_dimensions must be named by nonnegative interior-knot counts", call. = FALSE)
    }
    sizes <- suppressWarnings(as.integer(names_dimensions))
    if (anyNA(sizes) || anyDuplicated(sizes)) 
        stop("basis counts must be distinct representable integers", call. = FALSE)
    ord <- order(sizes)
    sizes <- sizes[ord]
    dimensions <- dimensions[ord]
    names(dimensions) <- as.character(sizes)
    folds <- .sam_capacity_foldid(sweep, dimensions, length(u))
    foldid <- folds$foldid
    fold_levels <- folds$folds
    weights <- folds$weights
    K <- length(fold_levels)
    rows <- lapply(seq_along(sizes), function(j) {
        z <- dimensions[[j]]
        size <- sizes[j]
        if (is.null(z)) {
            return(list(basis_size = size, candidate = NA_integer_, cv_mean = NA_real_, fold_losses = rep(NA_real_, 
                K), fold_differences = rep(NA_real_, K), one_se_scale = NA_real_, paired_one_se_scale = NA_real_, 
                eligible = FALSE, error = "basis dimension unavailable"))
        }
        if (!is.list(z) || !is.matrix(z$oof) || nrow(z$oof) != length(u) || !is.numeric(z$oof) || is.complex(z$oof) || 
            !is.data.frame(z$grid) || !is.numeric(z$selected) || length(z$selected) != 1L || !is.finite(z$selected) || 
            z$selected != floor(z$selected) || z$selected < 1L || z$selected > ncol(z$oof) || nrow(z$grid) != 
            ncol(z$oof) || !("cv_mse" %in% names(z$grid)) || !("eligible" %in% names(z$grid))) {
            stop("each available basis dimension must retain a valid selected OOF candidate", call. = FALSE)
        }
        candidate <- as.integer(z$selected)
        if (!isTRUE(z$grid$eligible[candidate]) || !is.finite(z$grid$cv_mse[candidate]) || any(!is.finite(z$oof[, 
            candidate]))) {
            return(list(basis_size = size, candidate = candidate, cv_mean = NA_real_, fold_losses = rep(NA_real_, 
                K), fold_differences = rep(NA_real_, K), one_se_scale = NA_real_, paired_one_se_scale = NA_real_, 
                eligible = FALSE, error = "within-capacity winner is ineligible"))
        }
        loss <- (u - z$oof[, candidate])^2
        fold_losses <- vapply(fold_levels, function(f) mean(loss[foldid == f]), numeric(1))
        pooled <- sum(weights * fold_losses)
        reported <- z$grid$cv_mse[candidate]
        verification_allowance <- 16 * .Machine$double.eps * max(1, length(u)) * max(1, abs(pooled), 
            abs(reported))
        if (abs(pooled - reported) > verification_allowance) {
            stop("u does not reproduce a retained selected-candidate CV loss", call. = FALSE)
        }
        list(basis_size = size, candidate = candidate, cv_mean = reported, fold_losses = fold_losses, 
            fold_differences = rep(NA_real_, K), one_se_scale = NA_real_, paired_one_se_scale = NA_real_, 
            eligible = TRUE, error = "")
    })
    names(rows) <- as.character(sizes)
    eligible <- which(vapply(rows, `[[`, logical(1), "eligible"))
    if (!length(eligible)) 
        stop("No eligible basis capacity", call. = FALSE)
    means <- vapply(rows, `[[`, numeric(1), "cv_mean")
    winner_index <- eligible[which.min(means[eligible])]
    winner <- rows[[winner_index]]
    paired_means <- rep(NA_real_, length(rows))
    for (j in seq_along(rows)) {
        if (!rows[[j]]$eligible) 
            next
        rows[[j]]$one_se_scale <- .sam_capacity_rule_scale(winner$fold_losses, weights)
        z <- dimensions[[j]]
        zw <- dimensions[[winner_index]]
        d <- (u - z$oof[, rows[[j]]$candidate])^2 - (u - zw$oof[, winner$candidate])^2
        rows[[j]]$fold_differences <- vapply(fold_levels, function(f) {
            mean(d[foldid == f])
        }, numeric(1))
        paired_means[j] <- sum(weights * rows[[j]]$fold_differences)
        rows[[j]]$paired_one_se_scale <- .sam_capacity_rule_scale(rows[[j]]$fold_differences, weights)
    }
    if (rule == "minimum") {
        chosen <- winner_index
        rule_eligible <- eligible[means[eligible] <= winner$cv_mean]
    }
    else if (rule == "one_se") {
        cutoff <- winner$cv_mean + rows[[winner_index]]$one_se_scale
        accepted <- which(vapply(rows, function(r) r$eligible && r$cv_mean <= cutoff, logical(1)))
        chosen <- accepted[which.min(sizes[accepted])]
        rule_eligible <- accepted
    }
    else {
        rule_eligible <- which(vapply(seq_along(rows), function(j) {
            if (!rows[[j]]$eligible) 
                return(FALSE)
            j == winner_index || paired_means[j] <= rows[[j]]$paired_one_se_scale
        }, logical(1)))
        chosen <- rule_eligible[which.min(sizes[rule_eligible])]
    }
    table <- data.frame(basis_size = sizes, candidate = vapply(rows, `[[`, integer(1), "candidate"), 
        cv_mean = means, paired_mean_difference = paired_means, one_se_scale = vapply(rows, `[[`, numeric(1), 
            "one_se_scale"), paired_one_se_scale = vapply(rows, `[[`, numeric(1), "paired_one_se_scale"), 
        eligible = vapply(rows, `[[`, logical(1), "eligible"), rule_eligible = seq_along(rows) %in% rule_eligible, 
        chosen = seq_along(rows) == chosen, error = vapply(rows, `[[`, character(1), "error"), stringsAsFactors = FALSE)
    table$fold_losses <- I(lapply(rows, `[[`, "fold_losses"))
    table$fold_differences <- I(lapply(rows, `[[`, "fold_differences"))
    table$fold_weights <- I(rep(list(weights), length(rows)))
    out <- dimensions[[chosen]]
    chosen_size <- sizes[chosen]
    chosen_candidate <- rows[[chosen]]$candidate
    old_metadata <- sweep$basis_selection
    if (is.null(old_metadata)) 
        old_metadata <- list()
    old_metadata$selected_basis_size <- chosen_size
    old_metadata$selected_candidate <- chosen_candidate
    old_metadata$capacity_candidates <- table
    old_metadata$capacity_rule <- rule
    old_metadata$capacity_rule_label <- if (rule == "minimum") {
        "Global minimum pooled selection-fold MSE; exact ties favor smaller capacity."
    }
    else if (rule == "one_se") {
        paste("Smallest capacity within one weighted fold-loss variability scale", "of the global minimum; selection heuristic, not a risk SE or CI.")
    }
    else {
        paste("Smallest capacity whose paired pooled loss increase is no larger", "than its weighted fold-difference variability scale; selection", 
            "heuristic, not a risk SE or CI.")
    }
    old_metadata$rule <- old_metadata$capacity_rule_label
    old_metadata$capacity_scale_scope <- paste("Fold variability is descriptive only: K-fold training sets overlap and", 
        "candidate selection uses the same folds; no confidence interpretation.")
    out$basis_selection <- old_metadata
    out$selected_basis_size <- chosen_size
    out$selected_candidate <- chosen_candidate
    out$basis_candidates <- sweep$basis_candidates
    out$basis_dimensions <- dimensions
    out$basis_errors <- sweep$basis_errors
    out$basis_reduction <- sweep$basis_reduction
    out$basis_knots <- sweep$basis_knots
    out$capacity_status <- sweep$capacity_status
    out$basis_elapsed_seconds <- sweep$basis_elapsed_seconds
    out$basis_fit_attempts <- sweep$basis_fit_attempts
    out$basis_ledger <- sweep$basis_ledger
    out$basis_fixed_3_baseline <- dimensions[["3"]]
    out$basis_total_fit_attempts <- sweep$basis_total_fit_attempts
    out$capacity_selection <- list(rule = rule, selected_basis_size = chosen_size, selected_candidate = chosen_candidate, 
        global_minimum_basis_size = winner$basis_size, table = table, foldid = foldid, fold_levels = fold_levels, 
        fold_weights = weights, scale_scope = old_metadata$capacity_scale_scope)
    out$capacity_decision <- out$capacity_selection
    out
}

