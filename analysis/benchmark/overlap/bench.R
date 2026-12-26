# Overlapping group lasso, matched-accuracy benchmark, one
# design and family per process, run from the package root:
#   Rscript analysis/benchmark/overlap/bench.R <design> <family> <forms: direct,latent> <ratio_direct> <ratio_latent> [nlambda] [cap]
# (the release designs and settings are the benchmark-overlap target of
# analysis/Makefile). Comparators: vennLasso 0.2.0 oglasso() (direct form),
# gglasso, sparsegl and adelie (latent form). VENNLASSO_COMMIT records the
# vennLasso source commit when it is installed from source.
# Phase 1 (accuracy): reference = sparsenal at tol 1e-10; every solver runs its
# ladder once per setting and stops at its first qualifying setting
#   direct: max relative objective gap over the path <= 1e-6 (no closed-form
#           stationarity residual exists for the direct penalty; see report)
#   latent: max relative objective gap <= 1e-6 and max KKT residual <= 1e-6
# A first run above `cap` seconds without qualifying ends a ladder.
# Phase 2 (timing): the default setting and the first qualifying setting of
# every solver, 5 samples each, interleaved across solvers, each sample after
# a quiet check (no other R process). Median reported.
source(file.path("analysis", "benchmark", "overlap", "common.R"))
a <- commandArgs(TRUE)
nm <- a[1]; fam <- a[2]; forms <- strsplit(a[3], ",")[[1]]
ratio_d <- as.numeric(a[4]); ratio_l <- as.numeric(a[5])
nl <- if (length(a) >= 6) as.integer(a[6]) else 20L
cap <- if (length(a) >= 7) as.numeric(a[7]) else 300
reps <- as.integer(Sys.getenv("OVERLAP_REPS", "5"))
odir <- file.path(OVL_OUT, paste0(nm, "_", fam)); dir.create(odir, recursive = TRUE, showWarnings = FALSE)
logf <- function(...) { cat(...); flush(stdout()) }
d <- make_data(nm, fam)
logf(sprintf("== %s %s: n=%d p=%d groups=%d rows(D)=%d latent copies=%d  [%s]\n", nm, fam, d$n, d$p,
             length(d$G), nrow(d$D), ncol(d$Z), format(Sys.time())))
solvers <- list(direct = c("sparsenal_direct", "oglasso"),
                latent = c("sparsenal_latent", "gglasso", "sparsegl", "adelie"))   # grpreg has a different penalty
other_r <- function() length(busy_r())
load_avg <- function() tryCatch(as.numeric(strsplit(trimws(gsub("[{}]", "", system("sysctl -n vm.loadavg", intern = TRUE))), " +")[[1]][1]), error = function(e) NA_real_)
pv <- function(p) tryCatch(as.character(utils::packageVersion(p)), error = function(e) NA_character_)
saveRDS(list(date = format(Sys.time()), commit = tryCatch(system2("git", c("rev-parse", "HEAD"), stdout = TRUE, stderr = FALSE), error = function(e) NA_character_),
             vennLasso_commit = Sys.getenv("VENNLASSO_COMMIT", NA_character_),
             R = R.version.string, blas = extSoftVersion()[["BLAS"]], lapack = La_library(), lib_paths = .libPaths(),
             versions = vapply(c("sparsenal", "vennLasso", "gglasso", "sparsegl", "adelie", "Matrix"), pv, "")),
        file.path(odir, "meta.rds"))
if (fam != "gaussian") solvers$direct <- character(0)

summ <- function(sc, Fref, form) {
  gap <- (sc[, "objective"] - Fref) / abs(Fref)
  ok <- is.finite(gap)
  k <- if (form == "latent") sc[, "kkt"] else rep(0, nrow(sc))
  list(max_gap = if (all(ok)) max(gap) else Inf,
       max_kkt = if (form == "latent") { if (all(ok)) max(k) else Inf } else NA_real_,
       min_gap = if (any(ok)) min(gap[ok]) else NA_real_,
       n_lower = sum(ok & gap < -1e-6), n_missing = sum(!ok))
}

for (form in forms) {
  if (!length(solvers[[form]])) next
  lam <- if (form == "direct") grid_direct(d, nl, ratio_d) else grid_latent(d, nl, ratio_l)
  scorer <- if (form == "direct") function(cf) score_direct(d, NULL, lam, cf) else
    function(cf) score_latent(d, lam, cf)
  rfile <- file.path(odir, paste0(form, "__reference.rds"))
  if (file.exists(rfile)) ref <- readRDS(rfile) else {
    sv <- paste0("sparsenal_", form)
    t <- elapsed(function() solver_fun[[sv]]$fit(d, lam, list(tol = 1e-10)))
    cf <- solver_fun[[sv]]$cf(t$value)
    sc <- scorer(cf)
    ref <- list(lambda = lam, objective = sc[, "objective"], kkt = if (form == "latent") sc[, "kkt"] else NULL,
                own_kkt = t$value$kkt, own_gap = t$value$gap, certified = t$value$certified,
                beta = if (form == "direct") cf$beta else NULL, seconds = t$seconds,
                own_objective = t$value$objective)
    saveRDS(ref, rfile)
  }
  logf(sprintf("  [%s] reference: %d/%d certified, own max KKT %.1e, own max gap %.1e%s, %.2f s\n",
               form, sum(ref$certified), length(lam), max(ref$own_kkt), max(ref$own_gap),
               if (form == "latent") sprintf(", recomputed max KKT %.1e", max(ref$kkt)) else "", ref$seconds))
  Fref <- ref$objective
  ## phase 1
  for (sv in solvers[[form]]) {
    bfile <- file.path(odir, paste0(form, "__", sv, "__ladder.rds"))
    if (file.exists(bfile)) { logf("  ", sv, ": ladder cached\n"); next }
    rows <- list()
    start <- if (grepl("sparsenal", sv)) as.integer(Sys.getenv("T27_SN_START", "1")) else 1L
    for (i in seq_along(ladders[[sv]])) {
      s <- ladders[[sv]][[i]]
      if (i < start) {
        rows[[i]] <- data.frame(solver = sv, setting = s$label, order = i, max_gap = NA, max_kkt = NA,
          min_gap = NA, n_lower = NA, n_missing = NA, coef_err = NA, first_seconds = NA,
          qualifies = FALSE, error = "not run (ladder started at the default)", n_cert = NA_integer_, n_points = length(lam))
        next
      }
      first <- tryCatch(elapsed(function() solver_fun[[sv]]$fit(d, lam, s)), error = function(e) e)
      if (inherits(first, "error")) {
        logf(sprintf("  %-17s %-36s ERROR %s\n", sv, s$label, conditionMessage(first)))
        rows[[i]] <- data.frame(solver = sv, setting = s$label, order = i, max_gap = Inf, max_kkt = Inf,
          min_gap = NA, n_lower = NA, n_missing = NA, coef_err = NA, first_seconds = NA,
          qualifies = FALSE, error = conditionMessage(first), n_cert = NA_integer_, n_points = length(lam))
        next
      }
      cf <- solver_fun[[sv]]$cf(first$value)
      sm <- summ(scorer(cf), Fref, form)
      cerr <- if (form == "direct") {
        m <- min(ncol(cf$beta), ncol(ref$beta))
        max(vapply(seq_len(m), function(j) max(abs(cf$beta[, j] - ref$beta[, j])) / (1 + max(abs(ref$beta[, j]))), 0))
      } else NA_real_
      q <- is.finite(sm$max_gap) && sm$max_gap <= 1e-6 && (form == "direct" || sm$max_kkt <= 1e-6)
      if (sv == "grpreg") q <- FALSE      # different objective: never matched
      rows[[i]] <- data.frame(solver = sv, setting = s$label, order = i, max_gap = sm$max_gap,
        max_kkt = sm$max_kkt, min_gap = sm$min_gap, n_lower = sm$n_lower, n_missing = sm$n_missing,
        coef_err = cerr, first_seconds = first$seconds, qualifies = q, error = NA_character_,
        n_cert = if (!is.null(first$value$certified)) sum(first$value$certified) else NA_integer_,
        n_points = length(lam))
      logf(sprintf("  %-17s %-36s gap %9.2e  kkt %9.2e  coef %8.1e  miss %d  %8.3f s%s\n", sv, s$label,
                   sm$max_gap, sm$max_kkt, cerr, sm$n_missing, first$seconds, if (q) "  qualifies" else ""))
      if (q) break
      if (first$seconds > cap) { logf(sprintf("  %-17s first run above %g s; ladder ended\n", sv, cap)); break }
    }
    saveRDS(do.call(rbind, rows), bfile)
  }
  ## phase 2: timing, interleaved
  tfile <- file.path(odir, paste0(form, "__timing.rds"))
  if (file.exists(tfile)) { logf("  timing cached\n"); next }
  jobs <- list()
  for (sv in solvers[[form]]) {
    ld <- readRDS(file.path(odir, paste0(form, "__", sv, "__ladder.rds")))
    idef <- grep("(default)", vapply(ladders[[sv]], `[[`, "", "label"), fixed = TRUE)[1]
    iq <- which(ld$qualifies)[1]
    pick <- unique(c(idef, iq)); pick <- pick[!is.na(pick)]
    for (i in pick) {
      # the default may lie beyond the first qualifying setting (sparsenal);
      # it is then fitted here once for its accuracy row
      if (i > nrow(ld) || !is.finite(ld$first_seconds[i])) {
        if (i != idef) next
      }
      role <- if (identical(i, idef) && isTRUE(ld$qualifies[i])) "default, matched" else if (identical(i, idef)) "default" else "matched"
      jobs[[length(jobs) + 1]] <- list(solver = sv, i = i, setting = ladders[[sv]][[i]], role = role)
    }
  }
  times <- matrix(NA_real_, length(jobs), reps); waits <- 0L
  oth <- matrix(NA_real_, length(jobs), reps); lav <- matrix(NA_real_, length(jobs), reps)
  for (r in seq_len(reps)) for (k in seq_along(jobs)) {
    jb <- jobs[[k]]
    waits <- waits + wait_quiet(logf)
    lav[k, r] <- load_avg()
    times[k, r] <- elapsed(function() solver_fun[[jb$solver]]$fit(d, lam, jb$setting))$seconds
    oth[k, r] <- other_r()
  }
  tim <- do.call(rbind, lapply(seq_along(jobs), function(k) data.frame(solver = jobs[[k]]$solver,
    setting = jobs[[k]]$setting$label, role = jobs[[k]]$role, median = stats::median(times[k, ]),
    min = min(times[k, ]), max = max(times[k, ]), runs = reps)))
  tim$other_r_max <- apply(oth, 1, max); tim$load_avg_max <- apply(lav, 1, max)
  attr(tim, "samples") <- times; attr(tim, "waits") <- waits
  attr(tim, "load") <- system("uptime", intern = TRUE)
  saveRDS(tim, tfile)
  print(tim, row.names = FALSE)
}
logf(sprintf("done %s\n", format(Sys.time())))
