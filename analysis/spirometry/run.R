# NHANES spirometry study: sparse additive models of log FEV1 with group
# lasso, group MCP and group TWIN penalties on whole spline terms of 55
# anthropometric, socioeconomic and laboratory predictors, a placebo check and
# stability over splits, independent-refit inference, and mgcv and a linear
# lasso on held-out error.
#
#   Rscript analysis/spirometry/run.R [--quick]
# Run from the package root, one process, under the memory guard (see
# analysis/README.md). Needs sparsenal and mgcv. The protocol is in
# analysis/spirometry/README.md. Each block of work is cached in
# analysis/spirometry/output/<full|quick>/ (ignored by git) together with the
# sparsenal version, so an interrupted run resumes; move that folder aside to
# rerun from scratch. --quick uses a reduced grid, two placebo draws, two
# stability splits, ten predictors for mgcv and 50 bootstrap resamples, and
# writes to analysis/spirometry/output/quick/ (not read by the article).
# Memory: n = 2,546 selection rows, at most 75 predictors x 16 basis columns,
# dense (about 25 MB per design); well below 4 GB.
source(file.path("analysis", "_common.R"))
suppressPackageStartupMessages({
  library(sparsenal)
  library(mgcv)
})
quick <- "--quick" %in% commandArgs(trailingOnly = TRUE)
n_time <- if (quick) 1L else 3L      # repeats of each timed fit_additive() call
n_boot <- if (quick) 50L else 2000L
n_placebo <- if (quick) 2L else 10L
n_placebo_cols <- 20L
n_stab <- if (quick) 2L else 10L
odir <- file.path("analysis", "spirometry", "output", if (quick) "quick" else "full")
dir.create(odir, recursive = TRUE, showWarnings = FALSE)
version <- as.character(utils::packageVersion("sparsenal"))

block <- function(name, expr) {        # cached unit of work, keyed by sparsenal version
  path <- file.path(odir, paste0(name, ".rds"))
  if (file.exists(path)) {
    z <- readRDS(path)
    if (identical(z$version, version)) { cat("[cached]", name, "\n"); return(z$value) }
  }
  t0 <- proc.time()[["elapsed"]]
  value <- expr
  saveRDS(list(version = version, value = value), path)
  cat(sprintf("[done] %s (%.0f s)\n", name, proc.time()[["elapsed"]] - t0))
  value
}
elapsed <- function(expr) { t0 <- proc.time()[["elapsed"]]; force(expr); proc.time()[["elapsed"]] - t0 }
timed <- function(f, reps) {          # median wall time over reps runs, and the last result
  out <- NULL
  tt <- vapply(seq_len(reps), function(r) elapsed(out <<- f()), 0)
  list(value = out, seconds = stats::median(tt), all_seconds = tt, runs = reps)
}

## Data and the fixed split (analysis/spirometry/prepare.R).
ddir <- file.path("vignettes", "articles", "data", "spirometry")
d <- utils::read.csv(file.path(ddir, "spirometry.csv"), stringsAsFactors = FALSE)
cb <- utils::read.csv(file.path(ddir, "spirometry-codebook.csv"), stringsAsFactors = FALSE)
predictors <- cb$variable
construct <- stats::setNames(cb$construct, cb$variable)
selection <- d[d$role == "selection", ]
inference <- d[d$role == "inference", ]
test <- d[d$role == "test", ]
nontest <- d[d$role != "test", ]
training <- rbind(selection, inference)
stopifnot(nrow(d) == 6365L, length(predictors) == 55L, nrow(selection) == 2546L, nrow(inference) == 2546L,
          nrow(test) == 1273L, setequal(selection$fold, 1:5), !anyNA(d[predictors]))
form <- stats::reformulate(predictors, response = "log_fev1")
gli <- c("RIDAGEYR", "BMXHT")          # the predictors of the GLI-2012 equations

## sparsenal additive fits (settings fixed in README.md before any fit).
lambda_fraction <- if (quick) exp(seq(0, log(0.05), length.out = 5L)) else exp(seq(0, log(0.01), length.out = 12L))
base_args <- list(formula = form, data = training, selection_rows = seq_len(nrow(selection)),
                  foldid = selection$fold, interior = if (quick) 3L else c(3L, 7L, 15L), capacity_rule = "minimum",
                  lambda_fraction = lambda_fraction,
                  curvature_fraction = if (quick) c(0, 1) else c(0, 0.25, 1, 4),
                  linear_candidate = TRUE, gamma = 3, tau = 1, tol = 1e-7, maxit = 2000L,
                  seed = make_seed("spirometry", "fit_additive"))   # unused: rows and folds are supplied
specs <- list(
  group_lasso = list(penalty = "lasso"),
  group_mcp = list(penalty = "mcp"),
  group_twin = list(penalty = "twin.b"),
  linear_lasso = list(penalty = "lasso", interior = 0L, curvature_fraction = 0, linear_candidate = FALSE))
pen3 <- c("group_lasso", "group_mcp", "group_twin")
args_for <- function(m, ...) { a <- base_args; a[names(specs[[m]])] <- specs[[m]]; e <- list(...); a[names(e)] <- e; a }

# Checks and summaries of one fit, used for the main, placebo and stability fits.
describe <- function(fit) {
  dg <- sparsenal_diagnostics(fit, folds = TRUE)
  sel <- fit$selection
  g <- sel$grid
  st <- summary(fit)$states
  a <- sel$fit$audit
  bad <- dg[!dg$converged, , drop = FALSE]
  excl <- g[!g$eligible, , drop = FALSE]
  list(attempts = nrow(dg), converged = sum(dg$converged), eligible_starts = sum(dg$eligible),
       unconverged = bad[, intersect(names(bad), c("sample", "basis_size", "candidate", "start", "fixed_point",
                                                    "relative_gap", "block_improvement", "iterations",
                                                    "rescue_status"))],
       excluded_candidates = excl[, intersect(names(excl), c("space", "basis_size", "curvature_fraction",
                                                             "lambda_fraction", "id", "cv_mse"))],
       excluded_cv_above_min = if (nrow(excl)) all(excl$cv_mse[is.finite(excl$cv_mse)] >
                                                     min(g$cv_mse[g$eligible])) else NA,
       selected_converged = isTRUE(sel$fit$converged),
       audit = a[intersect(names(a), c("objective", "dual", "gap", "relative_gap", "fixed_point",
                                       "max_relative_block_improvement", "material_negative_block_improvement",
                                       "certificate"))],
       basis_size = sel$selected_basis_size, space = g$space[sel$selected],
       capacity = sel$capacity_selection$table[, c("basis_size", "cv_mean", "chosen")],
       grid = g, selected = sel$selected, lambda_fraction = g$lambda_fraction[sel$selected],
       curvature_fraction = g$curvature_fraction[sel$selected], lambda = sel$fit$lambda, mu = sel$fit$mu,
       lambda_head = sel$lambda_head, states = st, component_norm = sel$fit$component_norm,
       kept = names(st)[st != "absent"], inference_ok = isTRUE(fit$inference_status$ok),
       basis = basis_info(fit),
       rescue = list(n_capped = sum(dg$iterations >= base_args$maxit, na.rm = TRUE),
                     n_rescued = sum(dg$rescue_status %in% "certified"),
                     status = table(dg$rescue_status),
                     newton_steps = dg$newton_iterations[dg$rescue_status %in% "certified"],
                     candidates = dg$candidate[dg$rescue_status %in% "certified"],
                     # tuning values of rescued starts: candidate numbers index the same
                     # lambda and curvature grid at every capacity (selection$config)
                     curvature_fraction = g$curvature_fraction[match(dg$candidate[dg$rescue_status %in% "certified"], g$id)],
                     lambda_fraction = g$lambda_fraction[match(dg$candidate[dg$rescue_status %in% "certified"], g$id)],
                     selected_rescued = sum(dg$selected & dg$rescue_status %in% "certified", na.rm = TRUE)))
}
mse <- function(e) mean(e^2)
# Run a fit_additive() call and keep its warnings (basis reductions are reported
# as warnings); attaches them as attribute "warnings".
with_warnings <- function(expr) {
  w <- character()
  value <- withCallingHandlers(expr, warning = function(c) { w <<- c(w, conditionMessage(c)); invokeRestart("muffleWarning") })
  attr(value, "warnings") <- unique(w)
  value
}
# Basis-reduction records of one fit (NULL on older builds).
basis_info <- function(fit) {
  sel <- fit$selection
  bk <- sel$basis_knots
  list(capacity_status = sel$capacity_status, basis_reduction = sel$basis_reduction,
       basis_knots_reduced = if (!is.null(bk)) bk[bk$reduced, , drop = FALSE] else NULL,
       basis_knots_changed = if (!is.null(bk)) bk[bk$interior_used != bk$basis_size, , drop = FALSE] else NULL,
       warnings = attr(fit, "warnings"))
}

fits <- list(); fit_info <- list()
for (m in names(specs)) {
  z <- block(paste0("main_", m), {
    tm <- timed(function() with_warnings(do.call(fit_additive, args_for(m))), n_time)
    list(fit = tm$value, seconds = tm$seconds, all_seconds = tm$all_seconds, runs = tm$runs)
  })
  fits[[m]] <- z$fit
  fit_info[[m]] <- c(describe(z$fit), list(seconds = z$seconds, all_seconds = z$all_seconds, runs = z$runs))
  fi <- fit_info[[m]]
  cat(sprintf("%s: %.1f s, kept %d (%s), space %s, capacity %d, lambda_fraction %.4g, curvature %s, %d/%d starts accepted\n",
              m, fi$seconds, length(fi$kept), paste(table(fi$states[fi$kept]), names(table(fi$states[fi$kept])),
                                                   collapse = ", "),
              fi$space, fi$basis_size, fi$lambda_fraction, format(fi$curvature_fraction), fi$converged, fi$attempts))
}

## The group lasso and linear lasso blocks were computed before the Newton rescue
## for capped MCP and TWIN starts and do not reach that code (checked by refitting
## blocks; README.md), so they are reused. Their timing is measured again here so
## that all fit_additive() times come from one build and one run. The refit is
## compared with the cached fit, and the times replace the cached ones.
retime <- list()
for (m in c("group_lasso", "linear_lasso")) {
  retime[[m]] <- block(paste0("retime_", m), {
    tm <- timed(function() with_warnings(do.call(fit_additive, args_for(m))), n_time)
    a <- tm$value$selection$fit; b <- fits[[m]]$selection$fit
    list(seconds = tm$seconds, all_seconds = tm$all_seconds, runs = tm$runs,
         same_theta = identical(a$theta, b$theta), same_objective = identical(a$audit$objective, b$audit$objective),
         same_grid_cv = identical(tm$value$selection$grid$cv_mse, fits[[m]]$selection$grid$cv_mse))
  })
  fit_info[[m]][c("seconds", "all_seconds", "runs")] <- retime[[m]][c("seconds", "all_seconds", "runs")]
  stopifnot(retime[[m]]$same_theta, retime[[m]]$same_objective, retime[[m]]$same_grid_cv)
  cat(sprintf("%s retimed: %.1f s (selected theta, objective and CV grid identical to the cached fit)\n", m, retime[[m]]$seconds))
}

## Inference: independent projection refit on the inference rows (group MCP
## prespecified; the other two are recorded as well).
tests_of <- function(inf) data.frame(
  test = names(inf$tests), df1 = vapply(inf$tests, `[[`, numeric(1), "df1"),
  df2 = vapply(inf$tests, `[[`, numeric(1), "df2"),
  statistic = vapply(inf$tests, `[[`, numeric(1), "statistic"),
  p_value = vapply(inf$tests, `[[`, numeric(1), "p_value"),
  p_holm = vapply(inf$tests, `[[`, numeric(1), "p_holm"), row.names = NULL)
inference_res <- lapply(fits[pen3], function(f) {
  if (!isTRUE(f$inference_status$ok)) return(list(ok = FALSE, status = f$inference_status))
  inf <- infer(f)
  tt <- tests_of(inf)
  list(ok = TRUE, tests = tt, rank = inf$rank, residual_df = inf$residual_df, sigma_hat = inf$sigma_hat,
       n = nrow(inference),
       whole_holm = sub(":whole$", "", tt$test[grepl(":whole$", tt$test) & tt$p_holm < 0.05]),
       nonlinear_holm = sub(":nonlinear$", "", tt$test[grepl(":nonlinear$", tt$test) & tt$p_holm < 0.05]))
})
for (m in pen3) if (isTRUE(inference_res[[m]]$ok))
  cat(sprintf("%s refit: rank %d, df %d; whole Holm: %s; nonlinear Holm: %s\n", m, inference_res[[m]]$rank,
              inference_res[[m]]$residual_df, paste(inference_res[[m]]$whole_holm, collapse = ","),
              paste(inference_res[[m]]$nonlinear_holm, collapse = ",")))

## Component curves: age and height, plus the two other terms with the
## largest function norm in the group MCP selection fit (rule fixed in advance).
gm <- fits$group_mcp
nr_mcp <- gm$selection$fit$component_norm
others <- setdiff(names(sort(nr_mcp[nr_mcp > 0], decreasing = TRUE)), gli)[1:2]
top <- c(gli, others[!is.na(others)])
curves <- lapply(fits, function(f) {
  e <- additive_effects(f, terms = top, target = "prediction", n = 101L)
  data.frame(term = e$term, x = e$x, estimate = e$estimate)
})
band_terms <- intersect(top, fit_info$group_mcp$kept)
bands <- if (isTRUE(inference_res$group_mcp$ok) && length(band_terms)) {
  sim <- additive_effects(gm, terms = band_terms, target = "inference", interval = "simultaneous", n = 101L)
  pw <- additive_effects(gm, terms = band_terms, target = "inference", interval = "pointwise", n = 101L)
  stopifnot(identical(sim$x, pw$x), identical(sim$term, pw$term))
  list(curve = data.frame(term = sim$term, x = sim$x, estimate = sim$estimate, sim_lower = sim$lower,
                          sim_upper = sim$upper, pw_lower = pw$lower, pw_upper = pw$upper),
       band_scope = attr(sim, "band_scope"))
} else NULL

## mgcv comparator at its default basis (k = 10), on the selection rows;
## one timed run each.
gam_pred <- if (quick) predictors[1:10] else predictors
gam_form <- stats::as.formula(paste("log_fev1 ~", paste0("s(", gam_pred, ")", collapse = " + ")))
gams <- list(); gam_info <- list()
for (m in c("mgcv", "mgcv_select")) {
  z <- block(paste0("main_", m), {
    tm <- timed(function() mgcv::gam(gam_form, data = selection, method = "REML", select = (m == "mgcv_select")), 1L)
    list(fit = tm$value, seconds = tm$seconds, runs = tm$runs)
  })
  gams[[m]] <- z$fit
  gam_info[[m]] <- list(seconds = z$seconds, runs = z$runs, converged = isTRUE(z$fit$converged),
                        edf = stats::setNames(summary(z$fit)$edf, gam_pred), total_edf = sum(z$fit$edf),
                        n_coef = length(stats::coef(z$fit)))
  cat(sprintf("%s: %.1f s, converged %s, total edf %.1f, terms with edf > 0.1: %d\n", m, z$seconds,
              gam_info[[m]]$converged, gam_info[[m]]$total_edf, sum(gam_info[[m]]$edf > 0.1)))
}
med <- vapply(selection[predictors], stats::median, 0)
grid_x <- split(curves$group_mcp$x, curves$group_mcp$term)
curves[names(gams)] <- lapply(gams, function(g) {
  do.call(rbind, lapply(intersect(top, gam_pred), function(p) {
    nd <- as.data.frame(as.list(med))[rep(1, length(grid_x[[p]])), ]
    nd[[p]] <- grid_x[[p]]
    tm <- stats::predict(g, newdata = nd, type = "terms")[, paste0("s(", p, ")")]
    # center to average zero over the selection rows, like the sparsenal curves
    ctr <- mean(stats::predict(g, newdata = selection, type = "terms")[, paste0("s(", p, ")")])
    data.frame(term = p, x = grid_x[[p]], estimate = unname(tm) - ctr)
  }))
})

## Task measure: held-out MSE of log FEV1 on the test rows, with a bootstrap
## of the test rows.
pred <- c(lapply(fits, function(f) unname(stats::predict(f, test))),
          lapply(gams, function(g) unname(as.numeric(stats::predict(g, newdata = test)))))
err <- lapply(pred, function(p) test$log_fev1 - p)
scores <- data.frame(method = names(pred), mse = vapply(err, mse, 0),
                     mae = vapply(err, function(e) mean(abs(e)), 0), row.names = NULL)
scores$kept <- c(vapply(fit_info, function(z) length(z$kept), 0L),
                 vapply(gam_info, function(z) sum(z$edf > 0.1), 0L))
set.seed(make_seed("spirometry", "bootstrap"))
boot <- t(vapply(seq_len(n_boot), function(b) {
  ii <- sample.int(nrow(test), replace = TRUE)
  r <- vapply(err, function(e) mse(e[ii]), 0)
  r - r[["group_mcp"]]
}, numeric(length(err))))
scores$diff_vs_group_mcp <- scores$mse - scores$mse[scores$method == "group_mcp"]
scores$boot_lower <- apply(boot, 2, stats::quantile, 0.025)
scores$boot_upper <- apply(boot, 2, stats::quantile, 0.975)
print(scores)

## Placebo check: in each draw, permuted copies of 20 randomly chosen
## predictors over the selection rows; selection rows only, same folds.
placebo_rows <- list()
for (r in seq_len(n_placebo)) {
  set.seed(make_seed("spirometry", "placebo", r))
  src <- sample(predictors, n_placebo_cols)
  sel_p <- selection
  pl_names <- paste0("placebo_", seq_len(n_placebo_cols))
  for (j in seq_along(src)) sel_p[[pl_names[j]]] <- sample(sel_p[[src[j]]])
  form_p <- stats::reformulate(c(predictors, pl_names), response = "log_fev1")
  for (m in pen3) {
    z <- block(sprintf("placebo_%02d_%s", r, m), {
      f <- with_warnings(do.call(fit_additive, args_for(m, formula = form_p, data = sel_p, inference = FALSE,
                                                        selection_rows = NULL)))
      ds <- describe(f)
      ds$grid <- NULL; ds$capacity <- NULL
      ds
    })
    nr <- z$component_norm
    names(nr) <- c(predictors, pl_names)
    kept_real <- intersect(z$kept, predictors)
    placebo_rows[[length(placebo_rows) + 1L]] <- data.frame(
      draw = r, method = m, real_retained = length(kept_real),
      placebo_retained = sum(z$kept %in% pl_names),
      max_placebo_norm = max(nr[pl_names]),
      min_kept_real_norm = if (length(kept_real)) min(nr[kept_real]) else NA_real_,
      placebos_above_min_real = if (length(kept_real)) sum(nr[pl_names] > min(nr[kept_real])) else NA_integer_,
      real_above_max_placebo = sum(nr[kept_real] > max(nr[pl_names])),
      space = z$space, lambda_fraction = z$lambda_fraction,
      curvature_fraction = if (is.null(z$curvature_fraction)) NA_real_ else z$curvature_fraction,
      basis_size = z$basis_size, attempts = z$attempts, converged = z$converged,
      selected_converged = z$selected_converged, excluded_cv_above_min = z$excluded_cv_above_min,
      n_reduced = { br <- z$basis$basis_reduction; if (is.null(br)) NA_integer_ else length(unique(br$predictor)) },
      n_rescued = if (is.null(z$rescue)) NA_integer_ else z$rescue$n_rescued,
      n_capped = if (is.null(z$rescue)) NA_integer_ else z$rescue$n_capped,
      selected_rescued = if (is.null(z$rescue)) NA_integer_ else z$rescue$selected_rescued,
      n_warnings = length(z$basis$warnings),
      capacities_eligible = { cs <- z$basis$capacity_status
        if (is.null(cs)) NA_character_ else paste(cs$basis_size[cs$eligible], collapse = ",") },
      sources = paste(src[match(intersect(z$kept, pl_names), pl_names)], collapse = ";"))
  }
}
placebo <- do.call(rbind, placebo_rows)
print(placebo[, c("draw", "method", "real_retained", "placebo_retained", "space", "converged", "attempts")])

## Stability over splits: new selection halves of the 5,092 non-test rows.
stab_rows <- list(); stab_states <- list()
for (s in seq_len(n_stab)) {
  set.seed(make_seed("spirometry", "stability", s))
  idx <- sort(sample.int(nrow(nontest), nrow(selection)))
  folds <- sample(rep(seq_len(5L), length.out = length(idx)))
  for (m in pen3) {
    z <- block(sprintf("stability_%02d_%s", s, m), {
      f <- with_warnings(do.call(fit_additive, args_for(m, data = nontest[idx, ], inference = FALSE,
                                                        selection_rows = NULL, foldid = folds)))
      ds <- describe(f)
      ds$grid <- NULL; ds$capacity <- NULL
      ds$test_mse <- mse(test$log_fev1 - stats::predict(f, test))
      ds
    })
    stab_states[[length(stab_states) + 1L]] <- data.frame(split = s, method = m, term = predictors,
                                                          state = unname(z$states[predictors]))
    stab_rows[[length(stab_rows) + 1L]] <- data.frame(
      split = s, method = m, kept = length(z$kept), nonlinear = sum(z$states == "nonlinear"),
      constructs = length(unique(construct[z$kept])), space = z$space, lambda_fraction = z$lambda_fraction,
      basis_size = z$basis_size, test_mse = z$test_mse, attempts = z$attempts, converged = z$converged,
      selected_converged = z$selected_converged, excluded_cv_above_min = z$excluded_cv_above_min,
      n_reduced = { br <- z$basis$basis_reduction; if (is.null(br)) NA_integer_ else length(unique(br$predictor)) },
      n_rescued = if (is.null(z$rescue)) NA_integer_ else z$rescue$n_rescued,
      n_capped = if (is.null(z$rescue)) NA_integer_ else z$rescue$n_capped,
      selected_rescued = if (is.null(z$rescue)) NA_integer_ else z$rescue$selected_rescued,
      n_warnings = length(z$basis$warnings),
      capacities_eligible = { cs <- z$basis$capacity_status
        if (is.null(cs)) NA_character_ else paste(cs$basis_size[cs$eligible], collapse = ",") })
  }
}
stability <- do.call(rbind, stab_rows)
stability_states <- do.call(rbind, stab_states)
print(stability)

cpu <- tryCatch(system("sysctl -n machdep.cpu.brand_string", intern = TRUE), error = function(e) NA_character_)
versions <- c(sparsenal = version, mgcv = as.character(utils::packageVersion("mgcv")))
meta <- list(n = nrow(d), n_selection = nrow(selection), n_inference = nrow(inference), n_test = nrow(test),
             p = length(predictors), constructs = unique(cb$construct), lambda_fraction = lambda_fraction,
             interior = base_args$interior, n_boot = n_boot, n_placebo = n_placebo, n_placebo_cols = n_placebo_cols,
             n_stab = n_stab, n_time = n_time, top = top, gli = gli, cpu = cpu, R = R.version.string,
             versions = versions, quick = quick,
             earlier_mgcv_seconds = 344.284)   # the same mgcv call in the run of 2026-11-02 (kept in output/aside-2026-11-03-pre18i)
# Interior knots of the age term of the selected group MCP fit, in years, and the
# spread of the selection fit's residuals on the inference rows by age (no new fit).
pr_mcp <- gm$selection$fit$prepared
age_basis <- pr_mcp$bases[[match("RIDAGEYR", pr_mcp$predictor_names)]]
age_range <- range(selection$RIDAGEYR)
age_knots <- age_range[1] + diff(age_range) * age_basis$knots[-c(1L, length(age_basis$knots))]
resid_inf <- inference$log_fev1 - unname(stats::predict(gm, inference))
resid_sd_age <- c(`20 to 29` = stats::sd(resid_inf[inference$RIDAGEYR >= 20 & inference$RIDAGEYR <= 29]),
                  `70 to 79` = stats::sd(resid_inf[inference$RIDAGEYR >= 70 & inference$RIDAGEYR <= 79]))
seeds <- list(test = make_seed("spirometry", "test"), split = make_seed("spirometry", "split"),
              folds = make_seed("spirometry", "folds"),
              noise_check = make_seed("spirometry", "noise-check"),
              placebo = vapply(seq_len(n_placebo), function(r) make_seed("spirometry", "placebo", r), 0L),
              stability = vapply(seq_len(n_stab), function(s) make_seed("spirometry", "stability", s), 0L),
              bootstrap = make_seed("spirometry", "bootstrap"),
              fit_additive = make_seed("spirometry", "fit_additive"))
summary <- list(fits = fit_info, inference = inference_res, bands = bands, mgcv = gam_info, curves = curves,
                scores = scores, placebo = placebo, stability = stability, stability_states = stability_states,
                construct = construct, meta = meta, age_knots = age_knots, resid_sd_age = resid_sd_age)
if (quick) {
  saveRDS(summary, file.path(odir, "quick_summary.rds"))
} else {
  out_path <- write_results(summary, "spirometry", "summary", seed_info = seeds)
  # drop the machine-specific library path that sessionInfo() records for sparsenal
  z <- readRDS(out_path)
  si <- attr(z, "sessionInfo")
  attr(si$otherPkgs$sparsenal, "file") <- "DESCRIPTION"
  attr(z, "sessionInfo") <- si
  saveRDS(z, out_path)
}
cat("done\n")
