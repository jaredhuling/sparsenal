# Lasso census harness: one cell per process.
#
#   Rscript analysis/benchmark/census/census.R --cell=<id> [--quick] [--reps=5] [--cap=300] [--force] [--guards]
#
# --guards adds the stall rule and the predicted-cap skip
# of helpers.R (ladder_guard_stalled, ladder_guard_predict) to every ladder:
# a setting that improves neither the largest KKT residual nor the largest
# objective excess by a factor 2 ends the ladder, and the previous setting (the
# first at the accuracy floor) is timed reps times and recorded as the
# ladder's "floor"; a setting whose predicted time exceeds LADDER_SKIP_MULTIPLE
# (helpers.R, 4) times the cap is skipped
# and ends the ladder.
#   Rscript analysis/benchmark/census/census.R --list   (prints the cell table and counts)
#
# Run from the package root, one cell per process, under rslot.py + memguard.py,
# with the package under test installed from a clean build (R_MAKEVARS_USER =
# an empty file) and glmnet available. Results: analysis/benchmark/output/
# census/cells/<id>.rds (gitignored); analysis/benchmark/import_census.R turns
# them into vignettes/articles/results/benchmark/census.rds. The release-path
# cells are the lasso cells of the Gaussian, binomial and Poisson
# families. The comparators of a cell are the benchmark set of comp.R
# (BENCH_COMPARATORS: glmnet, adelie, biglasso, ncvreg for the lasso)
# that applies to it (comp_for); T22_COMPS=glmnet gives the glmnet-only cells.
# CENSUS_OUT moves the output folder (analysis/benchmark/output/census-broad).
# No forking: cv.sparsenal(parallel = FALSE),
# cv.biglasso(ncores = 1), cv.hqreg(ncores = 1), oem(ncores = 1); single-threaded
# reference BLAS.
#
# Protocol (analysis/benchmark/README.md, matched-accuracy rule):
#  path mode  common grid of nlambda points from sparsenal's lambda_max down to
#             ratio * lambda_max; reference sparsenal at tol 1e-10 (Huber:
#             fit_robust solver_tol 1e-9); every solver at its default (timed,
#             labeled "default, not matched accuracy", with its gap and KKT), then
#             over its ladder to the first setting whose largest relative
#             objective gap is <= 1e-6 and largest KKT residual <= 1e-6 (crit
#             "gap" where no residual is defined: gap only). Median of reps runs.
#  cv mode    10 folds from make_seed("t22census", "folds", id) shared by all
#             packages. (a) defaults: cv.sparsenal() and each competitor's own CV
#             at its defaults and own grid; (b) same grid and matched settings:
#             each package's CV over cv.sparsenal's master grid at the first
#             ladder setting that qualifies on the full data at that grid, with a
#             fold-1 check of both against a fold-1 reference at tol 1e-10;
#             (c) agreement of the CV curves at the same grid and of lambda.min.
#             x = NULL: data thinning (cv.sparsenal default, 5 parts); no
#             like-for-like competitor CV. Huber: cv_robust() against cv.hqreg()
#             (different tuning procedures; defaults only).
#  alo mode   cv.sparsenal(method = "alo") against exact 10-fold cv.sparsenal.
#  Splits     one extra run of the sparsenal default with trace() timers on the
#             native entry points and certificate routines (core.R): engine,
#             certificate, second pass (18n), setup, R overhead, and for CV the
#             time outside the fits (fold slicing, prediction, losses).
source(file.path("analysis", "benchmark", "census", "core.R"))
source(file.path(CENSUS, "cells.R"))
# Times are without Apple's Accelerate library, which only Macs have; accelerate.R measures the gain from it.
Sys.setenv(SPARSENAL_ACCELERATE = "0")
suppressPackageStartupMessages({ library(sparsenal); library(Matrix) })

args <- commandArgs(TRUE)
argval <- function(k, default = NULL) { v <- sub(paste0("^--", k, "="), "", grep(paste0("^--", k, "="), args, value = TRUE)); if (length(v)) v else default }
quick <- "--quick" %in% args
reps <- as.integer(argval("reps", if (quick) 1L else 5L))
cap <- as.numeric(argval("cap", 300))
guards <- "--guards" %in% args
cells <- census_cells()
if ("--list" %in% args) {
  print(table(cells$mode, cells$priority))
  cat(nrow(cells), "cells\n")
  utils::write.csv(cells, file.path(WORK, "cells.csv"), row.names = FALSE)
  quit(save = "no")
}
id <- argval("cell")
row <- cells[cells$id == id, ]
if (nrow(row) != 1L) stop("unknown cell ", id)
odir <- file.path(WORK, if (quick) "cells_quick" else "cells")
dir.create(odir, recursive = TRUE, showWarnings = FALSE)
ofile <- file.path(odir, paste0(id, ".rds"))
if (file.exists(ofile) && !"--force" %in% args) { cat("cached:", ofile, "\n"); quit(save = "no") }
logf <- function(...) { cat(...); flush(stdout()) }
logf(sprintf("== %s (%s, priority %d)\n", id, row$mode, row$priority))

ctx <- cell_context(row, quick)
n <- length(ctx$y); p <- if (is.null(ctx$x)) length(ctx$y) else ncol(ctx$x)
logf(sprintf("   n = %d, p = %d, comps: %s\n", n, p, row$comps))
comps <- if (nzchar(row$comps)) strsplit(row$comps, ";")[[1]] else character()
# The benchmark comparator set of comp.R (bench_comps) for the cell's
# penalty and family; T22_COMPS (comma separated) overrides it, for example
# T22_COMPS=glmnet for the glmnet-only cells.
comps <- intersect(comps, if (nzchar(Sys.getenv("T22_COMPS"))) strsplit(Sys.getenv("T22_COMPS"), ",")[[1]] else
  bench_comps(row$penalty, row$famkey))
# The objective mapping of these pairs is a different objective (verify.R):
# they are timed at defaults only and never as matched accuracy.
not_matched <- function(cp) (cp == "ncvreg" && ctx$penalty == "mcp" && ctx$famkey != "gaussian") ||
  (cp == "grpreg" && ctx$penalty == "groupmcp" && ctx$famkey != "gaussian") ||
  (cp == "picasso" && (ctx$penalty == "mcp" || ctx$famkey != "gaussian"))
sn_tols <- c(1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
ladder_of <- function(sv) {
  l <- if (sv == "sparsenal") lapply(sn_tols, function(t) list(label = sprintf("tol = %g%s", t, if (t == 1e-6) " (default)" else ""), tol = t)) else COMP[[sv]]$ladder
  if (quick) l <- l[unique(c(1, ceiling(length(l) / 2), length(l)))]
  l
}
default_of <- function(sv) if (sv == "sparsenal") list(label = "tol = 1e-06 (default)", tol = 1e-6) else COMP[[sv]]$ladder[[1]]
fit_of <- function(sv, lam, s) if (sv == "sparsenal") sn_fit(ctx, lam, s$tol) else COMP[[sv]]$fit(ctx, lam, s)
cf_of <- function(sv, f) if (sv == "sparsenal") sn_cf(f) else COMP[[sv]]$cf(f, ctx)

# 1-minute load average, and certified counts of a sparsenal fit or CV.
load_avg <- function() tryCatch(as.numeric(strsplit(trimws(gsub("[{}]", "", system("sysctl -n vm.loadavg", intern = TRUE))), " +")[[1]][1]), error = function(e) NA_real_)
cert_count <- function(v) tryCatch({
  if (inherits(v, "cv.sparsenal")) c(full = sum(v$sparsenal.fit$certified), N = length(v$lambda),
    folds = sum(v$fold_diagnostics$certified), NK = length(v$fold_diagnostics$certified), eligible = sum(v$eligible))
  else if (inherits(v, "sparsenal")) c(full = sum(v$certified), N = length(v$certified)) else NULL
}, error = function(e) NULL)
# Time one setting: first run scored, then reps - 1 more; median wall time.
time_setting <- function(fun, score = NULL, reps) {
  first <- tryCatch(elapsed(fun), error = function(e) e)
  if (inherits(first, "error")) return(list(error = conditionMessage(first), seconds = NA))
  sm <- if (!is.null(score)) tryCatch(score(first$value), error = function(e) e) else NULL
  if (inherits(sm, "error")) return(list(error = paste("scoring failed:", conditionMessage(sm)), seconds = NA))
  times <- first$seconds; load <- other_r_load(); la <- load_avg()
  reps <- if (first$seconds > 150) min(reps, 3L) else reps   # 22b: 3 runs when the first run exceeds 150 s
  if (reps > 1L && first$seconds <= cap * 4) for (r in seq_len(reps - 1L)) {
    times <- c(times, elapsed(fun)$seconds); load <- max(load, other_r_load()); la <- max(la, load_avg()) }
  list(seconds = stats::median(times), runs = length(times), times = times, other_r = load, load_avg = la, score = sm,
       certified = cert_count(first$value), value = first$value)
}
ladder_run <- function(sv, settings, fun_of, score, reps) {
  out <- list(); first_times <- numeric(); prev <- NULL; floor <- NULL
  for (s in settings) {
    pred <- if (guards) ladder_guard_predict(first_times) else NA_real_
    if (is.finite(pred) && pred > LADDER_SKIP_MULTIPLE * cap) {
      logf(sprintf("   %-9s %-32s skipped: predicted over %gx cap (%.0f s > %g s); ladder ended\n", sv, s$label,
                   LADDER_SKIP_MULTIPLE, pred, LADDER_SKIP_MULTIPLE * cap))
      out[[s$label]] <- list(setting = s, error = sprintf("skipped: predicted over %gx cap (%.0f s)", LADDER_SKIP_MULTIPLE, pred), skipped = TRUE)
      break
    }
    r <- time_setting(function() fun_of(s), score, reps = 1L)
    if (!is.null(r$error)) { logf(sprintf("   %-9s %-32s ERROR %s\n", sv, s$label, r$error))
      out[[s$label]] <- list(setting = s, error = r$error); next }
    q <- isTRUE(r$score$qualifies)
    first_times <- c(first_times, r$seconds)
    if (q && reps > 1L) r <- c(time_setting(function() fun_of(s), NULL, reps)[c("seconds", "runs", "times", "other_r", "load_avg")], list(score = r$score, certified = r$certified))
    logf(sprintf("   %-9s %-32s gap %9.2e kkt %9.2e %9.3f s%s\n", sv, s$label, r$score$max_gap,
                 r$score$max_kkt, r$seconds, if (q) "  qualifies" else ""))
    out[[s$label]] <- list(setting = s, seconds = r$seconds, runs = r$runs, other_r = r$other_r, load_avg = r$load_avg, certified = r$certified,
                           max_gap = r$score$max_gap, max_kkt = r$score$max_kkt, qualifies = q,
                           n_lower = r$score$n_lower, n_higher_stationary = r$score$n_higher_stationary)
    if (q) break
    cur <- c(max_kkt = r$score$max_kkt, max_gap = r$score$max_gap, n_missing = r$score$n_missing)
    if (guards && !isTRUE(s$no_stall_check) && ladder_guard_stalled(prev$acc, cur)) {
      p0 <- out[[prev$label]]
      rr <- if (reps > 1L) time_setting(function() fun_of(p0$setting), NULL, reps) else NULL
      if (!is.null(rr) && is.null(rr$error)) { out[[prev$label]]$seconds <- rr$seconds; out[[prev$label]]$runs <- rr$runs }
      floor <- list(setting = p0$setting, seconds = out[[prev$label]]$seconds, max_kkt = p0$max_kkt, max_gap = p0$max_gap,
                    note = if (is.finite(p0$max_kkt)) sprintf("not reached: accuracy floor at %.1e", p0$max_kkt) else
                      sprintf("not reached: path ends early at every setting (%d lambda%s missing)", as.integer(prev$acc[["n_missing"]]), if (prev$acc[["n_missing"]] == 1) "" else "s"))
      logf(sprintf("   %-9s %s (settings %s and %s); ladder ended\n", sv, floor$note, p0$setting$label, s$label))
      break
    }
    prev <- list(label = s$label, acc = cur)
    if (r$seconds > cap) { logf(sprintf("   %-9s first run above %g s without qualifying; ladder ended\n", sv, cap)); break }
  }
  attr(out, "floor") <- floor
  out
}
first_qualifying <- function(lad) { q <- Filter(function(z) isTRUE(z$qualifies), lad); if (length(q)) q[[1]]$setting else NULL }

meta <- list(date = format(Sys.time()), sparsenal = as.character(utils::packageVersion("sparsenal")),
             commit = census_commit(), R = R.version.string, blas = extSoftVersion()[["BLAS"]],
             la_library = La_library(), load_avg_at_start = load_avg(), lib_paths = .libPaths(),
             competitors = vapply(unique(c("glmnet", "Matrix", comps)), function(p) tryCatch(as.character(utils::packageVersion(p)), error = function(e) NA_character_), ""),
             quick = quick, reps = reps, cap = cap, guards = guards, other_r_at_start = other_r_load(),
             cpu = tryCatch(system("sysctl -n machdep.cpu.brand_string", intern = TRUE), error = function(e) NA))
res <- list(row = row, meta = meta, n = n, p = p)
# Warm-up (untimed): one small fit per package, so first-call costs (package
# loading, JIT, C++ static setup) do not enter the first timed run.
warmup <- function() {
  if (is.null(ctx$x) || startsWith(ctx$penalty, "huber_")) return(invisible())
  nn <- min(n, 60L); pp <- min(p, 10L); sub <- ctx
  sub$x <- ctx$x[seq_len(nn), seq_len(pp), drop = FALSE]; sub$y <- ctx$y[seq_len(nn)]
  if (!is.null(ctx$group)) sub$group <- ctx$group[seq_len(pp)]
  if (!is.null(ctx$D)) return(invisible())
  if (!is.null(ctx$bigx)) sub$bigx <- bigmemory::as.big.matrix(as.matrix(sub$x))
  lam0 <- tryCatch(grid_t22(sub, 3, 0.5), error = function(e) NULL)
  if (is.null(lam0)) return(invisible())
  old <- ctx; ctx <<- sub
  for (sv in c("sparsenal", comps)) try(fit_of(sv, lam0, default_of(sv)), silent = TRUE)
  ctx <<- old
  invisible()
}
warmup()

ratio_of <- function() {
  if (!is.na(row$ratio)) return(row$ratio)
  if (ctx$famkey != "gaussian" && !is.null(ctx$x) && n < p) return(0.02)
  if (is.null(ctx$x) || n < p) 1e-2 else 1e-3
}

## ------------------------------------------------------------------ path mode
path_mode <- function(lam, label = "path") {
  t <- elapsed(function() sn_fit(ctx, lam, if (startsWith(ctx$penalty, "huber_")) 1e-9 else 1e-10))
  ref <- t$value
  sc <- make_scoring(ctx, lam, ref)
  rs <- score_cf(sc, sn_cf(ref))
  Fref <- rs[, "objective"]
  df <- colSums(abs(as.matrix(ref$beta)) > 0)
  logf(sprintf("   reference: %d of %d certified, max KKT %.1e (recomputed %.1e), df %d to %d, crit %s, %.1f s\n",
               sum(ref$certified), length(lam), max(ref$kkt), suppressWarnings(max(rs[, "kkt"], na.rm = TRUE)),
               min(df), max(df), sc$crit, t$seconds))
  score <- function(f) summarize_t22(score_cf(sc, cf_of_cur(f)), Fref, sc$crit)
  out <- list(lambda = lam, reference = list(certified = ref$certified, kkt = ref$kkt, kkt_recomputed = rs[, "kkt"],
              objective = Fref, df = df, seconds = t$seconds), crit = sc$crit, solvers = list())
  for (sv in c("sparsenal", comps)) {
    cf_of_cur <<- function(f) cf_of(sv, f)
    d <- default_of(sv)
    dr <- time_setting(function() fit_of(sv, lam, d), score, reps)
    if (!is.null(dr$error)) logf(sprintf("   %-9s default ERROR %s\n", sv, dr$error)) else
      logf(sprintf("   %-9s %-32s gap %9.2e kkt %9.2e %9.3f s  [default, not matched accuracy]\n", sv, d$label,
                   dr$score$max_gap, dr$score$max_kkt, dr$seconds))
    lad <- if (not_matched(sv)) list() else ladder_run(sv, ladder_of(sv), function(s) fit_of(sv, lam, s), score, reps)
    out$solvers[[sv]] <- list(default = dr[setdiff(names(dr), "value")], ladder = lad,
                              matched = first_qualifying(lad), not_matched = not_matched(sv), floor = attr(lad, "floor"))
  }
  out
}
cf_of_cur <- NULL

## --------------------------------------------------------------------- splits
split_run <- function(fun, warm = 2L) {
  stage_instrument()
  # Warm runs: the byte-code compiler compiles the traced functions during the
  # first calls (a one-off 0.5 s spike on the second call in the probe); after
  # that a traced fit takes the same time as an untraced one.
  for (w in seq_len(warm)) { .stage_reset(); invisible(fun()) }
  .stage_reset()
  t <- elapsed(fun)
  s <- stage_summary(t$seconds)
  for (f in c("sparsenal", grep("_cpp$", ls(asNamespace("sparsenal"), all.names = TRUE), value = TRUE)))
    suppressMessages(try(untrace(f, where = asNamespace("sparsenal")), silent = TRUE))
  logf("   split: ", paste(sprintf("%s %.3f", names(s$summary), s$summary), collapse = ", "), "\n")
  list(total = t$seconds, summary = s$summary, calls = s$calls)
}

## -------------------------------------------------------------------- CV mode
cv_sn <- function(foldid, tol = NULL, extra = list(), threads = "auto") {
  extra <- c(list(threads = threads), extra)
  if (startsWith(ctx$penalty, "huber_"))
    return(suppressWarnings(cv_robust(ctx$x, ctx$y, standardize = FALSE, penalty = sub("^huber_", "", ctx$penalty), foldid = foldid,
      groups = ctx$group, D = ctx$D, gamma = ctx$gamma %||% 3, tau = if (grepl("twin", ctx$penalty)) ctx$tau else NULL)))
  a <- c(list(x = ctx$x, y = ctx$y), sn_args(ctx), list(parallel = FALSE), extra)
  if (!is.null(ctx$x)) a$foldid <- foldid
  if (!is.null(tol)) a$tol <- tol
  suppressWarnings(do.call(sparsenal:::cv.sparsenal, a))
}
cv_curve <- function(cvf) list(lambda = cvf$lambda, cvm = cvf$cvm, lambda.min = cvf$lambda.min,
                               eligible = cvf$eligible, method = cvf$method)

# All-fold qualification  and clipped held-out
# binomial deviance . For each package, start at its
# full-data matched ladder index; on each training fold, fit at the current index
# and score against a sparsenal tol 1e-10 reference on that fold; when a fold
# fails, move to the next ladder setting. Folds checked at a looser setting than
# the final one are rechecked (up to 4 passes), so the returned index qualifies on
# all K folds. Held-out deviance with probabilities clipped to [1e-5, 1 - 1e-5]
# is accumulated from the fold fits at the final settings (binomial only).
heldout_dev_clipped <- function(cf, xte, yte, L) {
  b <- as.matrix(cf$beta); m <- min(ncol(b), L)
  out <- rep(NA_real_, L)
  if (m < 1) return(out)
  eta <- as.matrix(xte %*% b[, seq_len(m), drop = FALSE]) + rep(cf$a0[seq_len(m)], each = length(yte))
  pr <- pmin(pmax(stats::plogis(eta), 1e-5), 1 - 1e-5)
  out[seq_len(m)] <- colSums(-2 * (yte * log(pr) + (1 - yte) * log(1 - pr)))
  out
}
fold_select <- function(master, foldid, start) {
  K <- max(foldid); svs <- names(start)[!is.na(start)]
  if (!length(svs)) return(list(idx = as.list(start), per_fold = NULL))
  idx <- start[svs]; L <- length(master); binom <- ctx$famkey == "binomial"
  done_at <- matrix(NA_integer_, K, length(svs), dimnames = list(NULL, svs))
  rec <- list(); dev <- lapply(setNames(svs, svs), function(sv) matrix(NA_real_, L, K))
  refs <- vector("list", K); ctx_full <- ctx
  on.exit(ctx <<- ctx_full, add = TRUE)
  ok_sv <- function(sv) is.na(idx[[sv]]) || all(!is.na(done_at[, sv]) & done_at[, sv] == idx[[sv]])
  t0 <- proc.time()[["elapsed"]]
  for (pass in 1:4) {
    for (k in seq_len(K)) {
      need <- svs[vapply(svs, function(sv) !is.na(idx[[sv]]) && (is.na(done_at[k, sv]) || done_at[k, sv] != idx[[sv]]), TRUE)]
      if (!length(need)) next
      tr <- foldid != k
      ctx <<- within(ctx_full, { x <- x[tr, , drop = FALSE]; y <- y[tr] })
      if (!is.null(ctx_full$bigx)) ctx$bigx <<- bigmemory::as.big.matrix(as.matrix(ctx$x))
      if (is.null(refs[[k]])) {
        r0 <- sn_fit(ctx, master, 1e-10); sc0 <- make_scoring(ctx, master, r0)
        refs[[k]] <- list(ref = r0, F = score_cf(sc0, sn_cf(r0))[, "objective"], certified = sum(r0$certified)); rm(sc0)
      }
      sc <- make_scoring(ctx, master, refs[[k]]$ref)
      for (sv in need) repeat {
        s <- ladder_of(sv)[[idx[[sv]]]]
        f <- tryCatch(fit_of(sv, master, s), error = function(e) e)
        if (inherits(f, "error")) { sm <- list(max_gap = Inf, max_kkt = Inf, qualifies = FALSE); cf <- NULL } else {
          cf <- cf_of(sv, f); sm <- summarize_t22(score_cf(sc, cf), refs[[k]]$F, sc$crit) }
        rec[[length(rec) + 1L]] <- data.frame(pass = pass, fold = k, solver = sv, idx = idx[[sv]], setting = s$label,
          max_gap = sm$max_gap, max_kkt = sm$max_kkt, qualifies = isTRUE(sm$qualifies), stringsAsFactors = FALSE)
        logf(sprintf("   fold %2d %-9s %-30s gap %9.2e kkt %9.2e %s\n", k, sv, s$label, sm$max_gap, sm$max_kkt,
                     if (isTRUE(sm$qualifies)) "qualifies" else "DOES NOT QUALIFY"))
        if (isTRUE(sm$qualifies)) {
          done_at[k, sv] <- idx[[sv]]
          if (binom && !is.null(cf)) dev[[sv]][, k] <- heldout_dev_clipped(cf, ctx_full$x[!tr, , drop = FALSE], ctx_full$y[!tr], L)
          break
        }
        idx[[sv]] <- idx[[sv]] + 1L
        if (idx[[sv]] > length(ladder_of(sv))) { idx[[sv]] <- NA_integer_; break }
      }
      rm(sc); ctx <<- ctx_full
    }
    if (all(vapply(svs, ok_sv, TRUE))) break
  }
  for (sv in svs) if (!ok_sv(sv)) idx[[sv]] <- NA_integer_
  cvm_clipped <- if (binom) lapply(dev, function(D) rowSums(D) / length(foldid)) else NULL
  if (binom) for (sv in svs) if (is.na(idx[[sv]])) cvm_clipped[[sv]] <- NULL
  logf(sprintf("   fold check: %s (%.0f s)\n", paste(sprintf("%s -> %s", svs, vapply(svs, function(sv)
    if (is.na(idx[[sv]])) "not reached" else ladder_of(sv)[[idx[[sv]]]]$label, "")), collapse = "; "),
    proc.time()[["elapsed"]] - t0))
  list(idx = as.list(idx), start = as.list(start), per_fold = do.call(rbind, rec), cvm_clipped = cvm_clipped,
       ref_certified = vapply(refs, function(r) if (is.null(r)) NA_real_ else r$certified, 0), seconds = proc.time()[["elapsed"]] - t0)
}

cv_mode <- function() {
  K <- 10L
  set.seed(make_seed("t22census", "folds", id))
  foldid <- sample(rep(seq_len(K), length.out = n))
  out <- list(foldid = foldid)
  # (a) defaults, own grids
  set.seed(make_seed("t22census", "thin", id))
  sd0 <- time_setting(function() cv_sn(foldid, threads = "auto"), NULL, reps)
  if (!is.null(sd0$error)) { logf("   cv.sparsenal ERROR ", sd0$error, "\n"); out$sparsenal_default <- sd0; return(out) }
  cvd <- sd0$value
  master <- if (inherits(cvd, "cv.sparsenal")) cvd$lambda else NULL
  logf(sprintf("   cv.sparsenal default: %.3f s (%d lambdas, lambda.min index %s, method %s)\n", sd0$seconds,
               length(master), if (inherits(cvd, "cv.sparsenal")) cvd$index[["min"]] else NA,
               if (inherits(cvd, "cv.sparsenal")) cvd$method else class(cvd)[1]))
  out$sparsenal_default <- c(sd0[c("seconds", "runs", "times", "other_r", "load_avg", "certified")],
                             list(curve = if (inherits(cvd, "cv.sparsenal")) cv_curve(cvd) else NULL,
                                  threads = tryCatch(cvd$workflow_spec$threads_requested, error = function(e) NULL),
                                  thread_stats = tryCatch(cvd$workflow_spec$threads, error = function(e) NULL)))
  set.seed(make_seed("t22census", "thin", id))
  sd1 <- time_setting(function() cv_sn(foldid, threads = 1L), NULL, reps)
  logf(sprintf("   cv.sparsenal default threads = 1: %.3f s (auto %.3f s, auto/serial %.2f)\n", sd1$seconds, sd0$seconds, sd0$seconds / sd1$seconds))
  out$sparsenal_default_t1 <- c(sd1[c("seconds", "runs", "times", "other_r", "load_avg", "certified")],
                             list(curve = if (!is.null(sd1$value) && inherits(sd1$value, "cv.sparsenal")) cv_curve(sd1$value) else NULL,
                                  identical_cvm = tryCatch(isTRUE(all.equal(sd1$value$cvm, cvd$cvm, tolerance = 1e-10)), error = function(e) NA)))
  cvcomps <- Filter(function(cp) !is.null(COMP[[cp]]$cv), comps)
  for (cp in cvcomps) {
    r <- time_setting(function() COMP[[cp]]$cv(ctx, foldid, COMP[[cp]]$ladder[[1]], NULL), NULL, reps)
    if (!is.null(r$error)) { logf(sprintf("   %-9s CV default ERROR %s\n", cp, r$error)); out$comp_default[[cp]] <- r; next }
    logf(sprintf("   %-9s CV default (own grid): %.3f s  ratio vs auto %.2f, vs threads=1 %.2f  [not matched accuracy]\n", cp, r$seconds, r$seconds / sd0$seconds, r$seconds / sd1$seconds))
    out$comp_default[[cp]] <- c(r[c("seconds", "runs", "times", "other_r", "load_avg", "certified")], list(lambda.min = r$value$lambda.min,
                                nlambda = length(r$value$lambda)))
  }
  if (is.null(master) || !length(cvcomps) && startsWith(ctx$penalty, "huber_")) return(out)
  # (b) matched settings on the full data at the master grid, then CV at those settings
  if (length(master) && !startsWith(ctx$penalty, "huber_") && !is.null(ctx$x)) {
    pm <- path_mode(master, "cv-grid")
    out$full_grid_ladders <- pm
    # : the matched CV setting of each package is
    # the first ladder setting, starting from its full-data matched setting, at
    # which EVERY training fold qualifies against a tol 1e-10 fold reference
    # (the census checked fold 1 only). Applied to sparsenal and glmnet alike.
    lab_idx <- function(sv, s) if (is.null(s)) NA_integer_ else match(s$label, vapply(ladder_of(sv), `[[`, "", "label"))
    start <- c(sparsenal = lab_idx("sparsenal", pm$solvers$sparsenal$matched))
    for (cp in cvcomps) if (!not_matched(cp)) start[cp] <- lab_idx(cp, pm$solvers[[cp]]$matched)
    fs <- tryCatch(fold_select(master, foldid, start), error = function(e) { logf("   fold check ERROR ", conditionMessage(e), "\n"); NULL })
    out$fold_check <- fs
    sel <- function(sv) { v <- if (is.null(fs)) NULL else fs$idx[[sv]]; if (is.null(v) || is.na(v)) NULL else ladder_of(sv)[[v]] }
    s_sn <- sel("sparsenal")
    if (!is.null(s_sn)) {
      r1 <- time_setting(function() cv_sn(foldid, s_sn$tol, threads = 1L), NULL, reps)
      out$sparsenal_matched_t1 <- c(list(setting = s_sn), r1[c("seconds", "runs", "times", "other_r", "load_avg", "certified")])
      logf(sprintf("   cv.sparsenal matched threads = 1 (%s): %.3f s\n", s_sn$label, r1$seconds))
      r <- time_setting(function() cv_sn(foldid, s_sn$tol, threads = "auto"), NULL, reps)
      out$sparsenal_matched <- c(list(setting = s_sn), r[c("seconds", "runs", "times", "other_r", "load_avg", "certified")],
                                 list(curve = if (is.null(r$error)) cv_curve(r$value) else NULL, error = r$error))
      logf(sprintf("   cv.sparsenal matched (%s): %.3f s\n", s_sn$label, r$seconds))
    } else logf("   cv.sparsenal: no setting qualifies on every fold\n")
    for (cp in cvcomps) {
      s_cp <- sel(cp)
      if (is.null(s_cp)) { logf(sprintf("   %-9s CV matched: no setting qualifies on the full data and every fold\n", cp)); next }
      r <- time_setting(function() COMP[[cp]]$cv(ctx, foldid, s_cp, master), NULL, reps)
      if (!is.null(r$error)) { logf(sprintf("   %-9s CV matched ERROR %s\n", cp, r$error)); next }
      cv_c <- r$value
      a <- out$sparsenal_matched$curve
      agree <- if (!is.null(a) && !isTRUE(cv_c$own_grid) && length(cv_c$cvm)) {
        m <- min(length(a$cvm), length(cv_c$cvm)); ok <- which(a$eligible[seq_len(m)])
        ag <- list(max_rel_cvm_package = if (length(ok)) max(abs(cv_c$cvm[ok] - a$cvm[ok]) / abs(a$cvm[ok])) else NA,
                   same_lambda_min_package = isTRUE(all.equal(cv_c$lambda.min, a$lambda.min)))
        if (ctx$famkey == "binomial" && !is.null(fs$cvm_clipped[[cp]]) && !is.null(fs$cvm_clipped$sparsenal)) {
          # : both packages' held-out probabilities
          # clipped to [1e-5, 1 - 1e-5] (cv.glmnet's rule) from the fold fits at the
          # matched settings, then cvm by held-out mass.
          cs <- fs$cvm_clipped$sparsenal; cg <- fs$cvm_clipped[[cp]]
          ok2 <- ok[is.finite(cs[ok]) & is.finite(cg[ok])]
          ag$max_rel_cvm <- if (length(ok2)) max(abs(cg[ok2] - cs[ok2]) / abs(cs[ok2])) else NA
          ag$same_lambda_min <- length(ok2) > 0 && ok2[which.min(cs[ok2])] == ok2[which.min(cg[ok2])]
          ag$glmnet_refit_vs_package <- if (length(ok2)) max(abs(cg[ok2] - cv_c$cvm[ok2]) / abs(cv_c$cvm[ok2])) else NA
          ag$clipped <- TRUE
        } else { ag$max_rel_cvm <- ag$max_rel_cvm_package; ag$same_lambda_min <- ag$same_lambda_min_package; ag$clipped <- FALSE }
        ag
      } else list(max_rel_cvm = NA, same_lambda_min = NA, note = "own grid or no sparsenal curve")
      out$comp_matched[[cp]] <- c(list(setting = s_cp, full_data_setting = pm$solvers[[cp]]$matched),
                                  r[c("seconds", "runs", "times", "other_r", "load_avg", "certified")], list(agree = agree))
      logf(sprintf("   %-9s CV matched (%s, same grid): %.3f s  ratio %.2f  cvm rel diff %.1e%s, same lambda.min %s\n", cp,
                   s_cp$label, r$seconds, r$seconds / (out$sparsenal_matched$seconds %||% NA), agree$max_rel_cvm %||% NA,
                   if (isTRUE(agree$clipped)) " (both clipped)" else "", agree$same_lambda_min %||% NA))
    }
  }
  out
}

## -------------------------------------------------------------------- run
if (row$mode == "path") {
  lam <- grid_t22(ctx, if (quick) 10L else row$nlambda, ratio_of())
  res$path <- path_mode(lam)
  if (!startsWith(ctx$penalty, "huber_")) res$split <- split_run(function() sn_fit(ctx, lam, 1e-6))
} else if (row$mode == "cv") {
  res$cv <- cv_mode()
  if (!startsWith(ctx$penalty, "huber_")) {
    set.seed(make_seed("t22census", "thin", id))
    res$split <- split_run(function() cv_sn(res$cv$foldid, threads = 1L), warm = 1L)
  }
} else if (row$mode == "alo") {
  set.seed(make_seed("t22census", "folds", id))
  foldid <- sample(rep(seq_len(10L), length.out = n))
  ex <- time_setting(function() cv_sn(foldid), NULL, reps)
  al <- time_setting(function() cv_sn(foldid, extra = list(method = "alo")), NULL, reps)
  ok <- is.null(ex$error) && is.null(al$error)
  acc <- if (ok) { a <- al$value; e <- ex$value; m <- which(a$eligible & e$eligible)
    list(method = a$method, max_Hii = max(a$max_Hii %||% NA, na.rm = TRUE),
         median_rel_cvm = stats::median(abs(a$cvm[m] - e$cvm[m]) / abs(e$cvm[m])),
         index_min = c(alo = a$index[["min"]], exact = e$index[["min"]])) } else NULL
  logf(sprintf("   exact %.3f s, alo %.3f s (%s), ratio %.2f, median rel cvm diff %.2e, lambda.min index alo %s exact %s\n",
               ex$seconds, al$seconds, acc$method %||% al$error, ex$seconds / al$seconds, acc$median_rel_cvm %||% NA,
               acc$index_min[1] %||% NA, acc$index_min[2] %||% NA))
  res$alo <- list(exact = ex[setdiff(names(ex), "value")], alo = al[setdiff(names(al), "value")], accuracy = acc)
}
saveRDS(res, ofile)
logf("   saved ", ofile, "\n")
