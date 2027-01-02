.logaddexp <- function(a,b) {
  m <- pmax(a,b)
  m + log(exp(a-m)+exp(b-m))
}

# Euclidean norm of v within each group; groups are 0-based ids in [0, G).
.group_norms <- function(v, gid, G) {
  out <- numeric(G)
  s <- rowsum(as.numeric(v)^2, gid, reorder = FALSE)
  out[as.integer(rownames(s)) + 1L] <- sqrt(s[, 1])
  out
}

# Mean curvature per coefficient of the loss, c = (1/p) sum_j sum_i w_i
# (x_ij - xbar_j)^2, with weighted column means xbar_j when the model has an
# unpenalized intercept (GLM families) and xbar_j = 0 otherwise; c = mean(w)
# for denoising (x = NULL, the identity design). It is the loss_scale of
# generalized MCP and group fused MCP (inst/include/genmcp_lla.h), whose
# penalty c MCP(t; lambda / c, gamma) has slope lambda at zero, concavity
# c / gamma and knot gamma lambda / c. A design without curvature gives 1.
.mcp_mean_curvature <- function(x, weights, intercept, p) {
  c0 <- if (is.null(x)) sum(weights) / length(weights) else {
    W <- sum(weights)
    s2 <- as.numeric(Matrix::crossprod(x^2, weights))
    if (intercept && W > 0) s2 <- pmax(s2 - as.numeric(Matrix::crossprod(x, weights))^2 / W, 0)
    sum(s2) / p
  }
  if (is.finite(c0) && c0 > 0) c0 else 1
}

# Close to a saturated Poisson fit the two terms of the unit deviance
# can cancel. With d = (mu - y) / y, half the deviance is
# y * (d - log1p(d)). Sum the series through d^6 near zero.
.poisson_near_mean <- function(dev, y, mu, w) {
  i <- which(y > 0 & abs(mu - y) <= 1e-4 * y)
  d <- (mu[i] - y[i]) / y[i]
  dev[i] <- w[i] * y[i] * d^2 * (1 + d * (-2/3 + d * (1/2 + d * (-2/5 + d/3))))
  dev
}

.fit_objectives <- function(fields,spec,data,native=NULL,linear_predictor=NULL,contrasts=NULL) {
  nl <- length(fields$lambda); n <- length(data$y)
  loss <- penalty <- dev <- numeric(nl)
  joint <- theta_residual <- rep(NA_real_,nl)
  conditional_objective <- rep(NA_real_,nl)
  theta_converged <- rep(TRUE,nl)
  weights <- spec$resolved$observation_weights
  offset <- spec$resolved$offset
  denominator <- if (spec$capability$loss_normalization=="sum") 1 else n
  fam <- spec$family
  # Reuse RSS only with a native metric contract and canonical Gaussian
  # functions. A family object can override dev.resids while keeping its labels.
  canonical <- stats::gaussian()
  dev_env <- environment(fam$dev.resids)
  canonical_deviance <- identical(formals(fam$dev.resids),formals(canonical$dev.resids)) &&
    identical(body(fam$dev.resids),body(canonical$dev.resids)) &&
    !is.null(dev_env) && identical(parent.env(dev_env),asNamespace("stats")) &&
    !any(vapply(c("*","-","^","("),exists,logical(1),envir=dev_env,inherits=FALSE))
  # With observation weights the native RSS is n||b - A beta||^2 on rows
  # scaled by sqrt(w) (sum(w) = n) with y - offset, which is the weighted
  # deviance computed below, so it is reused in that case as well. The lasso
  # and MCP coordinate paths both return it (MCP routes other than coordinate
  # descent return none and are recomputed below).
  reuse_rss <- spec$penalty %in% c("lasso","mcp","genlasso") && fam$family=="gaussian" &&
    fam$link=="identity" && identical(fam$linkinv,canonical$linkinv) &&
    canonical_deviance &&
    identical(native$metric_contract,"gaussian-rss") &&
    length(native$deviance)==nl && all(is.finite(native$deviance)) &&
    all(native$deviance>=0) &&
    # the generalized lasso reports its own unweighted residual sum of squares
    (spec$penalty != "genlasso" || (all(weights==1) && all(offset==0)))
  # These native paths report weighted deviance at their returned state.
  # Reuse only the verified canonical logit/log metric, after matching both
  # callback definitions and referenced bindings. Each fit/fold supplies its
  # own native result; this shares no fitted state between training samples.
  metric_code <- if (fam$family=="binomial" && fam$link=="logit") 3L else
    if (fam$family=="poisson" && fam$link=="log") 7L else NA_integer_
  metric_family <- if (!is.na(metric_code))
    get(fam$family,envir=asNamespace("stats"))(fam$link) else NULL
  reuse_glm_dev <- spec$penalty %in% c("lasso","mcp") && !is.na(metric_code) &&
    identical(native$metric_contract,"glm-deviance") &&
    identical(native$metric_family_code,metric_code) &&
    length(native$dev)==nl && all(is.finite(native$dev)) &&
    all(native$dev>=0) &&
    .native_family_callback_matches(fam$linkinv,metric_family$linkinv) &&
    .native_family_callback_matches(fam$dev.resids,metric_family$dev.resids)
  # Linear predictors for the whole path in one product (one BLAS call
  # instead of one matrix-vector product per lambda).
  need_eta <- !reuse_rss && !reuse_glm_dev && !is.null(data$x)
  # A cross-validation fold may carry its training rows as an index into the
  # full design (R/cv-heldout.R); form them only where they are read.
  if (inherits(data$x, "sparsenal_fold_rows") &&
      (need_eta || spec$penalty %in% c("genmcp","groupfusedmcp")))
    data$x <- .cv_fold_rows_x(data$x)
  ETA <- if (need_eta && is.null(linear_predictor)) .fit_xbeta(data$x, fields$beta) else NULL
  # Generalized and group fused MCP: the penalty c MCP(t; lambda / c, gamma)
  # with c the mean curvature per coefficient (.mcp_mean_curvature).
  curvature <- if (spec$penalty %in% c("genmcp","groupfusedmcp"))
    spec$curvature %||% .mcp_mean_curvature(data$x, weights, intercept = !(fam$family=="gaussian" && fam$link=="identity"),
                        p = nrow(fields$beta))
  ridge <- spec$ridge %||% 0
  ridge_unit <- if (ridge > 0 && fam$family=="gaussian") {
    r <- as.numeric(data$y)-offset
    .ridge_unit(sqrt(weights*length(r)/sum(weights))*(r-sum(weights*r)/sum(weights)))
  } else 1
  # Reuse the path predictor when available. Standard families have
  # elementwise inverse links and deviances. A custom callback can
  # depend on its entire input, so leave its calls separate by point.
  path_dev <- if (reuse_rss) native$deviance else if (reuse_glm_dev) native$dev
  if (is.null(path_dev) && nl >= 4L && as.double(n) * nl <= 1e6 &&
      (!is.null(linear_predictor) || !is.null(ETA))) {
    gaussian <- fam$family == "gaussian" && fam$link == "identity" &&
      identical(fam$linkinv, canonical$linkinv) && canonical_deviance
    canonical_glm <- !is.null(metric_family) &&
      .native_family_callback_matches(fam$linkinv, metric_family$linkinv) &&
      .native_family_callback_matches(fam$dev.resids, metric_family$dev.resids)
    if (gaussian || canonical_glm) {
      eta <- linear_predictor %||% .sweep_cols(ETA, fields$a0, "+")
      if (any(offset != 0)) eta <- eta + offset
      w <- weights
      yy <- as.numeric(data$y)
      if (any(w <= 0)) {
        keep <- w > 0
        eta <- eta[keep, , drop = FALSE]
        w <- w[keep]
        yy <- yy[keep]
      }
      dj <- if (gaussian) w * (yy - eta)^2 else {
        mu <- fam$linkinv(as.numeric(eta))
        matrix(suppressWarnings(fam$dev.resids(rep(yy, nl), mu, rep(w, nl))), ncol = nl)
      }
      if (all(is.finite(dj))) {
        path_dev <- colSums(dj)
        if (isTRUE(metric_code == 7L)) {
          close <- which(path_dev <= sqrt(.Machine$double.eps) * sum(w))
          if (length(close)) {
            dim(mu) <- dim(eta)
            for (j in close) path_dev[j] <- sum(.poisson_near_mean(dj[, j], yy, mu[, j], w))
          }
        }
      }
    }
  }
  # Each column has the same groups and weights. Apply the same sum
  # of norms to all columns, without repeated group lookup.
  simple <- spec$penalty %in% c("lasso","sgl") && ridge == 0 &&
    !identical(spec$capability$coordinates, "latent-standardized") && is.matrix(fields$beta)
  if (simple && !is.null(path_dev) && nl >= 4L && length(fields$beta) <= 1e6) {
    bs <- fields$beta * spec$scale
    if (spec$penalty == "lasso") {
      pf <- fields$penalty.factor %||% rep(1,nrow(bs))
      if (all(is.finite(pf)))
        penalty <- fields$lambda * colSums(pf * abs(bs)) else simple <- FALSE
    } else {
      gid <- fields$groups
      gw <- fields$group.weights
      if (length(gid) == nrow(bs) && length(gw) && all(tabulate(gid+1L,length(gw)) > 0)) {
        norms <- sqrt(rowsum(bs^2, gid, reorder=TRUE))
        penalty <- fields$lambda * (fields$alpha * colSums(abs(bs)) +
          (1-fields$alpha) * colSums(gw * norms))
      } else simple <- FALSE
    }
    if (simple) {
      dev[] <- path_dev
      loss <- dev / (2*denominator)
      penalty <- as.numeric(penalty)
    }
  } else simple <- FALSE
  if (!simple) for (j in seq_len(nl)) {
    b <- fields$beta[,j]
    if (!is.null(path_dev)) dev[j] <- path_dev[j] else {
      eta <- if (!is.null(linear_predictor)) linear_predictor[, j] else
        (if (is.null(data$x)) b else ETA[, j]) + fields$a0[j]
      eta <- eta + offset
      mu <- fam$linkinv(eta)
      keep <- weights>0
      dj <- suppressWarnings(fam$dev.resids(data$y[keep],mu[keep],weights[keep]))
      dev[j] <- if (any(!is.finite(dj))) Inf else sum(dj)
      # The total can be small or negative even when the individual
      # means are finite. Respect user supplied deviance callbacks.
      if (isTRUE(metric_code == 7L) && is.finite(dev[j]) &&
          dev[j] <= sqrt(.Machine$double.eps) * sum(weights) &&
          .native_family_callback_matches(fam$dev.resids, metric_family$dev.resids))
        dev[j] <- sum(.poisson_near_mean(dj, data$y[keep], mu[keep], weights[keep]))
    }
    loss[j] <- dev[j]/(2*denominator)
    bs <- if (spec$capability$coordinates=="latent-standardized")
      (fields$latent %||% fields$gamma)[,j]*spec$scale[fields$colmap+1L] else b*spec$scale
    group_id <- if (spec$capability$coordinates=="latent-standardized") fields$gid else fields$groups
    lam <- fields$lambda[j]*(1-ridge)
    penalty[j] <- switch(spec$penalty,
      lasso={
        pf <- fields$penalty.factor %||% rep(1,length(bs))
        if (any(bs[is.infinite(pf)]!=0)) Inf else lam*sum(pf[is.finite(pf)]*abs(bs[is.finite(pf)]))
      },
      genlasso=lam*(fields$gamma*sum(abs(b))+sum(abs((if (is.null(contrasts)) as.numeric(fields$D %*% b) else contrasts[, j])))),
      genmcp={
        mass <- curvature
        u <- abs((if (is.null(contrasts)) as.numeric(fields$D %*% b) else contrasts[, j])); ll <- lam*(fields$d.weights %||% 1)/mass
        mass*sum(ifelse(u<=spec$gamma*ll,ll*u-u^2/(2*spec$gamma),spec$gamma*ll^2/2))
      },
      sgl={
        norms <- .group_norms(bs, group_id, length(fields$group.weights))
        lam*(fields$alpha*sum(abs(bs))+(1-fields$alpha)*sum(fields$group.weights*norms))
      },
      groupfused={
        u <- (if (is.null(contrasts)) as.numeric(fields$D %*% b) else contrasts[, j])
        norms <- .group_norms(u, fields$d.groups, length(fields$group.weights))
        lam*sum(fields$group.weights*norms)
      },
      mcp={
        u <- abs(bs); lj <- lam*(fields$penalty.factor %||% 1)
        ga <- spec$gamma_effective %||% spec$gamma
        sum(ifelse(u<=ga*lj,lj*u-u^2/(2*ga),ga*lj^2/2))
      },
      groupfusedmcp={
        mass <- curvature
        t <- .group_norms((if (is.null(contrasts)) as.numeric(fields$D %*% b) else contrasts[, j]), fields$d.groups, length(fields$group.weights))
        mu <- lam*fields$group.weights
        sum(ifelse(t<=spec$gamma*mu/mass,mu*t-mass*t^2/(2*spec$gamma),spec$gamma*mu^2/(2*mass)))
      },
      grouptwin.a=,
      grouptwin.b={
        t <- .group_norms(bs, group_id, length(fields$group.weights)); tt <- spec$tau
        r <- if (spec$penalty=="grouptwin.a") ifelse(t<=0,0,ifelse(t<=4*tt/3,1-((t-tt)/tt)^2,(32*tt/27)/t)) else
          ifelse(t<=0,0,ifelse(t<1.5*tt,1-((t-tt)/tt)^2,ifelse(t<=2*tt,((t-2*tt)/tt)^2+.5,.5)))
        lam*sum(fields$group.weights*r)
      },
      groupmcp={
        t <- .group_norms(bs, group_id, length(fields$group.weights))
        mu <- lam*fields$group.weights
        ga <- spec$gamma_effective %||% spec$gamma
        sum(ifelse(t<=ga*mu,mu*t-t^2/(2*ga),ga*mu^2/2))
      },
      ssl={
        # penalty.factor: coordinate j has rates lambda pf_j and lambda1 pf_j;
        # coordinates with pf_j = 0 are unpenalized and outside the mixture.
        th <- fields$theta[j]; pfj <- fields$penalty.factor %||% rep(1,length(bs))
        keep <- pfj>0; u <- abs(bs)[keep]; pk <- pfj[keep]
        l1 <- fields$lambda1*pk; l0 <- lam*pk
        log_slab <- log(th)+log(l1)-l1*u
        log_spike <- log1p(-th)+log(l0)-l0*u
        log_density <- .logaddexp(log_slab,log_spike)-log(2)
        log_zero <- log(th*l1+(1-th)*l0)-log(2)
        conditional <- sum(log_zero-log_density)/n
        joint[j] <- loss[j]+(-sum(log_density)-log(th)-log1p(-th))/n
        conditional_objective[j] <- loss[j]+conditional
        if (is.null(spec$theta)) {
          posterior <- exp(log_slab-.logaddexp(log_slab,log_spike))
          theta_residual[j] <- abs(th-(1+sum(posterior))/(sum(keep)+2))
          theta_converged[j] <- is.finite(theta_residual[j]) && theta_residual[j]<=1e-8
        }
        if (is.null(spec$theta)) joint[j]-loss[j] else conditional
      },
      gentwin.a=,gentwin.b=,groupfusedtwin.a=,groupfusedtwin.b={
        t <- .group_norms((if (is.null(contrasts)) as.numeric(fields$D %*% b) else contrasts[, j]), fields$d.groups, length(fields$group.weights)); tt <- spec$tau
        r <- if (spec$penalty %in% c("gentwin.a","groupfusedtwin.a")) ifelse(t<=0,0,ifelse(t<=4*tt/3,1-((t-tt)/tt)^2,(32*tt/27)/t)) else
          ifelse(t<=0,0,ifelse(t<1.5*tt,1-((t-tt)/tt)^2,ifelse(t<=2*tt,((t-2*tt)/tt)^2+.5,.5)))
        lam*sum(fields$group.weights*r)
      },
      twin.a={
        u <- abs(bs); t <- spec$tau; pfj <- fields$penalty.factor %||% 1
        lam*sum(pfj*ifelse(u<=4*t/3,1-((u-t)/t)^2,(32*t/27)/u))
      },
      twin.b={
        u <- abs(bs); t <- spec$tau; pfj <- fields$penalty.factor %||% 1
        lam*sum(pfj*ifelse(u<1.5*t,1-((u-t)/t)^2,ifelse(u<=2*t,((u-2*t)/t)^2+.5,.5)))
      }
    )
    if (ridge > 0) {
      # The level of the first part is lambda (1 - ridge) (R/ridge.R).
      pf <- fields$penalty.factor %||% rep(1,length(bs)); on <- bs != 0
      penalty[j] <- penalty[j]+fields$lambda[j]*ridge/(2*ridge_unit)*sum(pf[on]*bs[on]^2)
    }
  }
  list(loss=loss,penalty=penalty,objective=loss+penalty,deviance=dev,
       conditional_objective=conditional_objective,
       joint_objective=joint,theta_residual=theta_residual,theta_converged=theta_converged)
}

.fit_diagnostic_table <- function(fields,spec,native,finite=NULL) {
  nl <- length(fields$lambda)
  trace <- native$diagnostics
  if (!is.null(trace) && (nrow(trace) != nl || !identical(class(trace),"data.frame") ||
      !identical(attr(trace,"row.names"),seq_len(nl))))
    trace <- trace[seq_len(nl),,drop=FALSE]
  algorithms <- trace$algorithms %||% rep(spec$entry_point,nl)
  # Empty traces denote a legitimate zero-dimensional/intercept-only solve.
  algorithms[!nzchar(algorithms)] <- "intercept-only"
  reason <- ifelse(fields$certified,"certificate_passed","certificate_not_reached")
  limited <- !fields$certified & !is.na(fields$solver_termination_reason) &
    fields$solver_termination_reason=="iteration_limit"
  reason[limited] <- "iteration_limit"
  reason[!is.na(fields$solver_termination_reason) &
         fields$solver_termination_reason=="unbounded_descent"] <- "unbounded_descent"
  reason[!fields$certificate_valid] <- "certificate_unavailable"
  if (spec$penalty=="ssl" && is.null(spec$theta))
    reason[fields$coefficient_converged & !fields$theta_converged] <- "theta_not_converged"
  if (is.null(finite)) finite <- is.finite(fields$objective) & is.finite(fields$kkt) &
    colSums(!is.finite(fields$beta))==0 & is.finite(fields$a0)
  reason[!finite] <- "non_finite_result"
  cols <- list(lambda=fields$lambda,objective=fields$objective,
    loss=fields$loss,penalty=fields$penalty_value,residual=fields$kkt,
    relative_gap=if (is.null(fields$gap)) rep(NA_real_,nl) else fields$gap,
    relative_local_gap=if (is.null(fields$local_gap)) rep(NA_real_,nl) else fields$local_gap,
    tolerance=rep(fields$tol,nl),residual_type=rep(fields$residual_type,nl),
    certificate_valid=fields$certificate_valid,coefficient_converged=fields$coefficient_converged,
    solver_converged=fields$solver_converged,converged=fields$converged,
    certified=fields$certified,solver_route=algorithms,stopping_reason=reason,
    solver_termination_reason=fields$solver_termination_reason,
    legacy_passes=fields$npasses,theta_residual=fields$theta_residual,
    theta_converged=fields$theta_converged,joint_converged=fields$joint_converged,
    joint_objective=fields$joint_objective)
  extra <- setdiff(names(trace),c("point","algorithms"))
  # Solver output normally consists of one plain vector per column.
  # Attach the row count once. Preserve data.frame's name and recycling
  # rules for named vectors, arrays, classed objects and unusual traces.
  plain <- function(x) is.atomic(x) && is.null(attributes(x))
  if (nl && all(lengths(cols)==nl) && all(vapply(cols,plain,logical(1))) &&
      plain(fields$conditional_objective) && length(fields$conditional_objective)==nl) {
    out <- cols
    out$conditional_objective <- fields$conditional_objective
    if (!length(extra))
      return(structure(out,class="data.frame",row.names=.set_row_names(nl)))
    if (identical(class(trace),"data.frame") &&
        identical(attr(trace,"row.names"),seq_len(nl)) &&
        !any(extra %in% names(out)) && !anyDuplicated(names(trace)) &&
        !anyNA(extra) && all(nzchar(extra))) {
      out[extra] <- unclass(trace)[extra]
      return(structure(out,class="data.frame",row.names=seq_len(nl)))
    }
  }
  out <- do.call(data.frame,c(cols,list(stringsAsFactors=FALSE)))
  out$conditional_objective <- fields$conditional_objective
  if (length(extra)) out <- cbind(out,trace[extra])
  out
}

# Diagnostics of the Cox and multi-response Gaussian fits, which
# have their own drivers and no fit_spec: the leading columns of
# .fit_diagnostic_table from the fields these fits store. They keep the
# objective but not its loss and penalty parts (NA).
.family_driver_diagnostics <- function(fit) {
  nl <- length(fit$lambda)
  is_cox <- inherits(fit, "sparsenal_cox")
  # Formula/term and direct overlap wrappers remove the internal D matrix.
  structured <- is_cox && (!is.null(fit[["D"]]) ||
    fit$penalty %in% .cox_structured_penalties || identical(fit[["overlap"]], "direct"))
  convex <- if (structured) is.null(fit$local_gap) else if (is_cox) fit$penalty %in% c("lasso", "sgl") else TRUE
  kkt <- as.numeric(fit$kkt)
  valid <- is.finite(kkt)
  certified <- as.logical(fit$certified)
  converged <- as.logical(fit$converged)
  route <- if (is_cox) {
    if (structured) "cox Newton (penalty on D beta)"
    else if (fit$penalty %in% c("sgl", "groupmcp")) "cox proximal Newton (block coordinate descent)"
    else "cox proximal Newton"
  } else paste("mgaussian", fit$route %||% "block coordinate descent")
  reason <- ifelse(certified, "certificate_passed", "certificate_not_reached")
  reason[!valid] <- "certificate_unavailable"
  reason[!is.finite(fit$objective)] <- "non_finite_result"
  na <- rep(NA_real_, nl)
  out <- data.frame(lambda = fit$lambda, objective = fit$objective, loss = na, penalty = na,
    residual = kkt, relative_gap = if (is.null(fit$gap)) na else as.numeric(fit$gap),
    relative_local_gap = if (is.null(fit$local_gap)) na else as.numeric(fit$local_gap),
    tolerance = rep(fit$tol, nl),
    residual_type = rep(if (convex) "optimality" else "stationarity", nl),
    certificate_valid = valid, coefficient_converged = converged, solver_converged = converged,
    converged = converged, certified = certified, solver_route = rep(route, nl),
    stopping_reason = reason, solver_termination_reason = rep(NA_character_, nl),
    legacy_passes = as.integer(fit$npasses), stringsAsFactors = FALSE)
  if (is_cox) {
    if (length(fit$terms)) out$empty_runs <- .terms_empty_count(fit)
    out$curvature_refreshes <- as.integer(fit$refresh)
    for (k in intersect(c("diagonal_steps", "general_solves"), names(fit$diagnostics)))
      out[[k]] <- as.integer(fit$diagnostics[[k]])
    if (!is.null(fit$diagnostics$saturated)) out$saturated <- as.logical(fit$diagnostics$saturated)
  }
  out
}

#' Numerical diagnostics for a fitted path or cross-validation result
#'
#' Reports the original objective, residual and its meaning, requested
#' tolerance, actual algorithms, stopping status, and measured iteration/event
#' counts. Native counts include attempted, rejected, and refinement work at
#' each path point; shared path initialization is excluded. Zero means no such
#' work occurred, while NA means a counter is not available for that engine.
#' If a discarded coordinate path extends beyond the retained SSNAL fallback,
#' `fit$attempted_diagnostics` retains all attempted points and their work.
#' Line-search events refer to instrumented Newton/projected and GLM objective
#' searches; they exclude scalar root finding and proximal-gradient
#' majorization trials. Cold-restart acceptance counts explicit candidate
#' comparisons; structured in-place retries report attempts. Stopping reasons
#' describe the final certificate state and a known final iteration limit,
#' separately from internal event history. On Gaussian lasso adaptive sieving,
#' `solver_converged` and `solver_termination_reason` describe the last reduced
#' solve; the original-problem residual still determines certification.
#' Adaptive SSL additionally reports coefficient stationarity and the returned
#' theta's fixed-point residual separately. Joint convergence requires both.
#' The column `relative_gap` reports the relative duality gap of the lasso,
#' the sparse group lasso, the generalized lasso and the group fused lasso,
#' and `relative_local_gap` the relative gap of
#' the convex local model of the nonconvex coefficient penalties (MCP, group
#' MCP, SSL, TWIN, group TWIN) and of the nonconvex generalized penalties
#' (generalized MCP, generalized TWIN, group fused MCP, group fused TWIN),
#' the model that lies above the objective and
#' touches it at the point; certification requires each to be at most the
#' tolerance (`NA` for other penalties). A certified nonconvex point therefore
#' minimizes that convex model to within the fraction `tol` of its objective,
#' so one exact majorize-minimize step lowers the model by at most this
#' amount. This does not bound how much the objective itself can fall, and
#' the point need not be a local minimum.
#'
#' For a model with structured terms, `empty_runs` counts the runs of
#' empty levels with distinct fitted endpoints where the prediction
#' rule in [penalty_terms] applies. With `folds = TRUE` each fold has
#' its own count, based on its training rows. Different solvers can report
#' different quantities across folds. An entry is
#' `NA` when the solver does not report that quantity.
#'
#' For Cox fits (`family = "cox"`) and multi-response Gaussian fits
#' (`family = "mgaussian"`) and their cross-validation results the table has
#' the same leading columns; `loss` and `penalty` are `NA` (these fits store
#' only the objective), the solver route is that family's driver, and the
#' columns that describe other engines (theta, joint and conditional
#' objectives) are omitted. Cox fits add the curvature refreshes
#' (`curvature_refreshes`), the outer steps on the diagonal Hessian model
#' (`diagonal_steps`) and, for MCP, group MCP and TWIN, the per-point saturation
#' evidence (`saturated`). With a penalty on differences or on overlapping
#' groups they add instead the number of Newton steps solved by the general
#' solver (`general_solves`). For Cox models and multiple Gaussian
#' responses, `folds = TRUE` includes the training fit in each fold.
#' The `eligible` column indicates which values of lambda qualify for
#' selection. Cox results also report the number of uncertified values
#' in each fold in `fold_uncertified`.
#'
#' @param object a `sparsenal`, `cv.sparsenal`, `sparsenal_sharing_fit`,
#'   `sparsenal_sharing_comparison`, `sparsenal_additive_fit`,
#'   `sparsenal_robust_fit`, `sparsenal_robust_path` (one row per penalty),
#'   `sparsenal_robust_cv`, `sparsenal_cox`, `cv.sparsenal_cox`,
#'   `sparsenal_mgaussian` or `cv.sparsenal_mgaussian` object.
#'   Sharing comparisons also retain preparation and rank failures with their
#'   reasons. Additive fits report each requested start and its selection
#'   eligibility. For identical starts, `reused_from = "warm"` identifies the
#'   zero-start row that shares the warm solution's audit and adds no iterations.
#'   Convex primal-dual checks and nonconvex blockwise stationarity have
#'   different meanings.
#'   Robust fits report an original-Huber numerical audit, including dual
#'   feasibility and a conditional numerical primal-dual gap. Their augmented
#'   Gaussian subsolver status is reported separately.
#' @param folds include training-fold diagnostics for a CV object (default FALSE).
#'   When `fold.stop` ends the training paths early, the full sample retains
#'   the entire path. Each fold contributes rows only for the penalties fitted.
#' @return A data frame, one row per path point and sample. `sample` is `"full"`
#'   or a fold label. CV rows additionally record selection eligibility. A
#'   stationarity certificate does not establish a global nonconvex optimum.
#' @export
#' @examples
#' set.seed(1)
#' x <- matrix(rnorm(120), 30, 4)
#' fit <- sparsenal(x, rnorm(30), lambda = c(.2, .1))
#' sparsenal_diagnostics(fit)
sparsenal_diagnostics <- function(object,folds=FALSE) {
  if (inherits(object, c("sparsenal_robust_fit", "sparsenal_robust_cv", "sparsenal_robust_path")))
    return(.robust_diagnostics(object, folds = folds))
  if (inherits(object, "sparsenal_additive_fit")) return(.additive_diagnostics(object, folds = folds))
  if (inherits(object, "sparsenal_sharing_fit")) return(.sharing_fit_diagnostics(object$fit))
  if (inherits(object, "sparsenal_sharing_comparison")) {
    out <- object$diagnostics
    if (!isTRUE(folds)) out <- out[out$stage == "full", , drop = FALSE]
    rownames(out) <- NULL
    return(out)
  }
  is_cv <- inherits(object,"cv.sparsenal")
  fit <- if (is_cv) object$sparsenal.fit else object
  if (inherits(fit, c("sparsenal_cox", "sparsenal_mgaussian"))) {
    out <- cbind(sample = "full", .family_driver_diagnostics(fit), stringsAsFactors = FALSE)
    if (is_cv && length(object$fold_diagnostics$paths)) {
      out <- .append_fold_diagnostics(out, object, folds)
    } else if (is_cv && isTRUE(folds))
      warning(sprintf(paste0("cross-validation with family = '%s' keeps no per-fold diagnostics; ",
                             "only the full-data rows are returned%s."), fit$family,
                      if (inherits(fit, "sparsenal_cox"))
                        " (fold_uncertified and fold_points count the uncertified fold points)" else ""),
              call. = FALSE)
    rownames(out) <- NULL
    return(out)
  }
  if (!inherits(fit,"sparsenal") || is.null(fit$diagnostics))
    stop("Refit this model to obtain the current numerical diagnostics.",call.=FALSE)
  out <- cbind(sample="full",fit$diagnostics,stringsAsFactors=FALSE)
  if (is_cv) out <- .append_fold_diagnostics(out, object, folds)
  rownames(out) <- NULL
  out
}

.append_fold_diagnostics <- function(out, object, folds) {
  out$eligible <- object$eligible
  if (isTRUE(folds) && length(object$fold_diagnostics$paths)) {
    # All folds use the same prefix of the full path when fold.stop applies.
    eligible <- object$eligible
    fs <- object$workflow_spec$fold_stop
    if (isTRUE(fs$stopped)) eligible <- eligible[seq_len(fs$fitted)]
    pieces <- lapply(seq_along(object$fold_diagnostics$paths),function(k) {
      d <- object$fold_diagnostics$paths[[k]]
      d$eligible <- eligible
      cbind(sample=paste0("fold-",k),d,stringsAsFactors=FALSE)
    })
    # A reduced problem can use a different solver in each fold.
    # A counter that the solver does not report is unknown.
    pieces <- c(list(out), pieces)
    fields <- unique(unlist(lapply(pieces, names), use.names = FALSE))
    pieces <- lapply(pieces, function(d) {
      missing <- setdiff(fields, names(d))
      if (length(missing)) d[missing] <- NA
      d[fields]
    })
    out <- do.call(rbind, pieces)
  }
  rownames(out) <- NULL
  out
}
