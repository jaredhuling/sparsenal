# Import the lasso census and the overlapping group lasso timings into the
# results file read by the README and the benchmark article:
# vignettes/articles/results/benchmark/census.rds (through write_results()).
#
#   Rscript analysis/benchmark/import_census.R [--cells=DIR] [--par=DIR] [--overlap=DIR] [--check]
#
# Run from the package root. Defaults: --cells=analysis/benchmark/output/census/cells,
# --par=analysis/benchmark/output/census/par (census/census.R and census/par_arm.R),
# --overlap=analysis/benchmark/output/overlap (the overlap timing blocks, one
# directory per design and family). --check prints the tables and writes
# nothing. The function reads result blocks only; it fits nothing.
#
# Contents of census.rds:
#   path     one row per lasso cell and package: time and accuracy at the
#            package default on the common 50-point grid, and the first ladder
#            setting that reaches matched accuracy (relative objective gap and
#            KKT residual at most 1e-6 at every lambda), with its time.
#   cv       one row per lasso cell: 10-fold CV at matched accuracy (sparsenal
#            threads = 1 against serial cv.glmnet; threads = "auto" with k
#            threads against cv.glmnet(parallel = TRUE) on k PSOCK workers),
#            the CV curve agreement, and both packages' CV at their defaults on
#            their own grids.
#   overlap  list(direct, latent): the overlapping group lasso timings.
#   not_run  cells listed in the census but without a result file, with the reason.
#   meta     commit, R, BLAS, CPU, package versions and the rules used.
source(file.path("analysis", "_common.R"))

args <- commandArgs(trailingOnly = TRUE)
argval <- function(k, default) {
  v <- sub(paste0("^--", k, "="), "", grep(paste0("^--", k, "="), args, value = TRUE))
  if (length(v)) v else default
}
out_root <- file.path("analysis", "benchmark", "output")
cells_dir <- argval("cells", file.path(out_root, "census", "cells"))
par_dir <- argval("par", file.path(out_root, "census", "par"))
ovl_dir <- argval("overlap", file.path(out_root, "overlap"))
check_only <- "--check" %in% args
`%||%` <- function(a, b) if (is.null(a)) b else a
num <- function(x) if (is.null(x) || !length(x)) NA_real_ else as.numeric(x[[1]])
chr <- function(x) if (is.null(x) || !length(x)) NA_character_ else as.character(x[[1]])
mx <- function(...) { v <- suppressWarnings(as.numeric(unlist(list(...)))); v <- v[is.finite(v)]; if (length(v)) max(v) else NA_real_ }

# The release-path cells: the lasso for the three families on the simulated
# designs and on the Tecator spectra (analysis/benchmark/data/tecator/).
# (census/cells.R: Poisson has no large design, and sepa is binomial only).
designs <- list(gaussian = c("easy", "corr", "wide", "tall", "large", "sparse", "tecator"),
                binomial = c("easy", "corr", "wide", "tall", "large", "sepa", "sparse", "tecator"),
                poisson = c("easy", "corr", "wide", "tall", "sparse"))
ids <- function(mode) unlist(lapply(names(designs), function(f) sprintf("lasso__%s__%s____%s", f, designs[[f]], mode)))
part <- function(id, k) strsplit(id, "__", fixed = TRUE)[[1]][k]
rd <- function(f) if (file.exists(f)) readRDS(f) else NULL

## ------------------------------------------------------------ single paths
path_rows <- list(); missing <- character()
for (id in ids("path")) {
  r <- rd(file.path(cells_dir, paste0(id, ".rds")))
  if (is.null(r)) { missing <- c(missing, id); next }
  S <- r$path$solvers
  for (sv in names(S)) {
    s <- S[[sv]]; d <- s$default; lad <- s$ladder
    m <- if (!is.null(s$matched)) lad[[s$matched$label]] else NULL
    tried <- Filter(function(z) !is.null(z$max_gap), lad)
    last <- if (length(tried)) tried[[length(tried)]] else NULL
    # the most accurate setting tried with a complete path, and the slowest run tried
    acc <- vapply(tried, function(z) max(z$max_gap, z$max_kkt, na.rm = TRUE), 0)
    best <- if (any(is.finite(acc))) tried[[which.min(ifelse(is.finite(acc), acc, Inf))]] else NULL
    slow <- if (length(tried)) max(vapply(tried, function(z) num(z$seconds), 0), na.rm = TRUE) else NA_real_
    path_rows[[length(path_rows) + 1L]] <- data.frame(
      id = id, family = part(id, 2), design = part(id, 3), n = r$n, p = r$p, nlambda = length(r$path$lambda),
      solver = sv,
      default_setting = if (sv == "sparsenal") "tol = 1e-6" else sub(" \\(default\\)", "", names(lad)[1]),
      default_seconds = num(d$seconds), default_runs = num(d$runs),
      default_gap = num(d$score$max_gap), default_kkt = num(d$score$max_kkt),
      default_missing = num(d$score$n_missing),
      default_certified = if (is.null(d$certified)) NA_real_ else num(d$certified[["full"]]),
      reached = !is.null(m), matched_setting = chr(s$matched$label),
      matched_seconds = num(m$seconds), matched_runs = num(m$runs),
      matched_gap = num(m$max_gap), matched_kkt = num(m$max_kkt),
      last_setting = chr(last$setting$label), last_seconds = num(last$seconds),
      last_gap = num(last$max_gap), last_kkt = num(last$max_kkt),
      best_setting = chr(best$setting$label), best_seconds = num(best$seconds),
      best_gap = num(best$max_gap), best_kkt = num(best$max_kkt), slowest_seconds = slow,
      other_r = mx(d$other_r, m$other_r), load_avg = mx(d$load_avg, m$load_avg),
      reference_certified = sum(r$path$reference$certified), reference_points = length(r$path$reference$certified),
      reference_max_kkt = max(r$path$reference$kkt_recomputed, na.rm = TRUE),
      date = r$meta$date, commit = r$meta$commit, stringsAsFactors = FALSE)
  }
}
path <- do.call(rbind, path_rows)

## ------------------------------------------------------- cross-validation
cv_rows <- list()
for (id in ids("cv")) {
  r <- rd(file.path(cells_dir, paste0(id, ".rds")))
  if (is.null(r)) { missing <- c(missing, id); next }
  cv <- r$cv; m <- cv$sparsenal_matched; m1 <- cv$sparsenal_matched_t1; gm <- cv$comp_matched$glmnet
  a <- cv$sparsenal_default; a1 <- cv$sparsenal_default_t1; g <- cv$comp_default$glmnet
  pa <- rd(file.path(par_dir, paste0(id, ".rds")))
  k <- if (is.null(pa$k)) NA_integer_ else as.integer(pa$k)
  pf <- cv$fold_check$per_fold
  folds_ok <- function(sv) {
    v <- cv$fold_check$idx[[sv]]
    if (is.null(pf) || is.null(v) || is.na(v)) return(0L)
    length(unique(pf$fold[pf$solver == sv & pf$idx == v & pf$qualifies]))
  }
  cert <- a$certified
  cv_rows[[length(cv_rows) + 1L]] <- data.frame(
    id = id, family = part(id, 2), design = part(id, 3), n = r$n, p = r$p,
    nlambda = length(cv$full_grid_ladders$lambda), folds = length(unique(cv$foldid)),
    sparsenal_setting = chr(m$setting$label), glmnet_setting = chr(gm$setting$label),
    glmnet_full_data_setting = chr(gm$full_data_setting$label),
    reached_sparsenal = !is.null(m), reached_glmnet = !is.null(gm),
    folds_qualifying_sparsenal = folds_ok("sparsenal"), folds_qualifying_glmnet = folds_ok("glmnet"),
    t1_seconds = num(m1$seconds), glmnet_serial_seconds = num(gm$seconds),
    threads = k, auto_seconds = num(m$seconds),
    # k = 1: "auto" used one thread, and the multithreaded comparison is the serial one
    glmnet_parallel_seconds = if (is.na(k)) NA_real_ else if (k <= 1L) num(gm$seconds) else num(pa$parallel$seconds),
    cvm_max_rel_diff = num(gm$agree$max_rel_cvm), cvm_clipped = isTRUE(gm$agree$clipped),
    same_lambda_min = if (is.null(gm$agree$same_lambda_min)) NA else isTRUE(gm$agree$same_lambda_min),
    certified_full = num(cert[["full"]]), points_full = num(cert[["N"]]),
    certified_folds = num(cert[["folds"]]), points_folds = num(cert[["NK"]]),
    default_t1_seconds = num(a1$seconds), default_auto_seconds = num(a$seconds),
    default_glmnet_seconds = num(g$seconds), default_glmnet_nlambda = num(g$nlambda),
    default_sparsenal_nlambda = length(a$curve$lambda),
    other_r_matched = mx(m$other_r, m1$other_r, gm$other_r, pa$parallel$other_r),
    # other busy R processes recorded during each matched timing, and the spread of
    # cv.glmnet's serial repetitions (max / min - 1)
    other_r_t1 = num(m1$other_r), other_r_auto = num(m$other_r), other_r_glmnet_serial = num(gm$other_r),
    other_r_glmnet_parallel = num(pa$parallel$other_r),
    glmnet_serial_spread = if (length(gm$times)) max(gm$times) / min(gm$times) - 1 else NA_real_,
    other_r_default = mx(a$other_r, a1$other_r, g$other_r),
    load_avg = mx(m$load_avg, m1$load_avg, gm$load_avg),
    date = r$meta$date, commit = r$meta$commit, stringsAsFactors = FALSE)
}
cv <- do.call(rbind, cv_rows)

## ------------------------------------------- overlapping group lasso
ovl_designs <- list(c("venn", "gaussian"), c("diab_anc", "gaussian"), c("diab_desc", "gaussian"),
                    c("nested", "gaussian"), c("random", "gaussian"), c("tall_win", "gaussian"),
                    c("wide_win", "gaussian"), c("large_win", "gaussian"), c("tall_big", "gaussian"),
                    c("wide_big", "gaussian"), c("venn", "binomial"), c("tall_win", "binomial"))
ovl_pick <- function(dir, form, sv) {
  tim <- rd(file.path(dir, paste0(form, "__timing.rds")))
  ld <- rd(file.path(dir, paste0(form, "__", sv, "__ladder.rds")))
  if (is.null(ld) || is.null(tim)) return(NULL)
  q <- ld[ld$qualifies %in% TRUE, ]
  mt <- tim[tim$solver == sv & grepl("matched", tim$role), ]
  dt <- tim[tim$solver == sv & grepl("default", tim$role), ]
  dl <- ld[grepl("(default)", ld$setting, fixed = TRUE), ]
  fin <- ld[is.finite(ld$max_gap), ]
  data.frame(solver = sv, reached = nrow(q) > 0, matched_setting = if (nrow(q)) q$setting[1] else NA_character_,
             matched_seconds = if (nrow(mt)) mt$median[1] else NA_real_,
             default_seconds = if (nrow(dt)) dt$median[1] else NA_real_,
             default_gap = if (nrow(dl)) dl$max_gap[1] else NA_real_,
             default_kkt = if (nrow(dl)) dl$max_kkt[1] else NA_real_,
             best_gap = if (nrow(fin)) min(fin$max_gap) else NA_real_,
             best_kkt = if (nrow(fin)) suppressWarnings(min(fin$max_kkt, na.rm = TRUE)) else NA_real_,
             certified = if (nrow(q) && !is.null(q$n_cert)) q$n_cert[1] else NA_real_,
             points = if (nrow(q)) q$n_points[1] else ld$n_points[1],
             other_r = if (nrow(mt)) mt$other_r_max[1] else NA_real_, stringsAsFactors = FALSE)
}
ovl <- list(direct = NULL, latent = NULL); ovl_meta <- NULL
if (dir.exists(ovl_dir)) for (dz in ovl_designs) {
  dir <- file.path(ovl_dir, paste0(dz[1], "_", dz[2]))
  if (!dir.exists(dir)) next
  ovl_meta <- ovl_meta %||% rd(file.path(dir, "meta.rds"))
  forms <- list(direct = c("sparsenal_direct", "oglasso"),
                latent = c("sparsenal_latent", "gglasso", "sparsegl", "adelie"))
  for (form in names(forms)) {
    rows <- lapply(forms[[form]], function(sv) ovl_pick(dir, form, sv))
    rows <- do.call(rbind, rows)
    if (is.null(rows)) next
    rows$solver[startsWith(rows$solver, "sparsenal")] <- "sparsenal"
    ovl[[form]] <- rbind(ovl[[form]], cbind(design = dz[1], family = dz[2], rows, stringsAsFactors = FALSE))
  }
}

## ------------------------------------------------------------- checks
stopifnot(nrow(path) > 0, nrow(cv) > 0, !any(duplicated(path[, c("id", "solver")])),
          # every sparsenal default path is certified at every grid point
          all(path$default_certified[path$solver == "sparsenal"] == path$nlambda[path$solver == "sparsenal"]),
          # the multithreaded arm exists for every CV cell with a glmnet match
          all(!is.na(cv$threads[cv$reached_glmnet])))
not_run <- data.frame(id = missing, reason = ifelse(grepl("binomial__large", missing),
  "sparsenal default path did not finish in 60 minutes", "no result file"),
  stringsAsFactors = FALSE)

r0 <- rd(file.path(cells_dir, paste0(path$id[1], ".rds")))
meta <- list(commit = unique(c(path$commit, cv$commit)), dates = range(c(path$date, cv$date)),
             R = r0$meta$R, blas = basename(r0$meta$blas), cpu = r0$meta$cpu, reps = r0$meta$reps,
             cap = r0$meta$cap, glmnet = r0$meta$competitors[["glmnet"]],
             overlap_versions = ovl_meta$versions, overlap_commit = ovl_meta$commit,
             criterion = 1e-6, reference_tol = 1e-10,
             cv_rule = paste("each package's matched CV setting is the first ladder setting, starting at its",
                             "full-data matched setting, that qualifies on all 10 training folds against a",
                             "tol 1e-10 fold reference"),
             binomial_cv_clip = c(1e-5, 1 - 1e-5))
res <- list(path = path, cv = cv, overlap = ovl, not_run = not_run, meta = meta)

## ------------------------------------------------------------- print
fmt <- function(d) { d[] <- lapply(d, function(v) if (is.numeric(v)) signif(v, 3) else v); d }
w <- reshape(path[, c("family", "design", "n", "p", "solver", "default_seconds", "default_kkt", "default_gap",
                      "matched_seconds", "matched_setting")],
             idvar = c("family", "design", "n", "p"), timevar = "solver", direction = "wide")
w$ratio <- w$matched_seconds.glmnet / w$matched_seconds.sparsenal
print(fmt(w), row.names = FALSE)
cv$ratio_t1 <- cv$glmnet_serial_seconds / cv$t1_seconds
cv$ratio_auto <- cv$glmnet_parallel_seconds / cv$auto_seconds
print(fmt(cv[, c("family", "design", "t1_seconds", "glmnet_serial_seconds", "ratio_t1", "threads", "auto_seconds",
                 "glmnet_parallel_seconds", "ratio_auto", "glmnet_setting", "cvm_max_rel_diff", "same_lambda_min",
                 "other_r_matched", "other_r_default")]), row.names = FALSE)
cv$ratio_t1 <- NULL; cv$ratio_auto <- NULL
for (form in names(ovl)) if (!is.null(ovl[[form]]))
  print(fmt(ovl[[form]][, c("design", "family", "solver", "reached", "matched_setting", "matched_seconds",
                            "default_seconds", "default_gap")]), row.names = FALSE)
print(not_run, row.names = FALSE)
if (!check_only)
  cat("wrote", write_results(res, "benchmark", "census",
      seed_info = list(design = 'make_seed("t22census", design, size, family, grouped)',
                       folds = 'make_seed("t22census", "folds", id)',
                       overlap = 'make_seed("t27", design, family)')), "\n")
