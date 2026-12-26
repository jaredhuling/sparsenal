# Summarize the benchmark blocks into the results file read by the article
# (vignettes/articles/benchmark.Rmd) and by the package README.
#
#   Rscript analysis/benchmark/summarize.R [--quick]
#
# Reads analysis/benchmark/output/<full|quick>/merged.rds written by run.R.
# --quick writes analysis/benchmark/output/quick/summary.rds instead of the
# results file.
source(file.path("analysis", "_common.R"))
quick <- "--quick" %in% commandArgs(trailingOnly = TRUE)
odir <- file.path("analysis", "benchmark", "output", if (quick) "quick" else "full")
m <- readRDS(file.path(odir, "merged.rds"))

# registry keys (vignettes/_style.R) of the sparsenal method in each design
key_of <- c(lasso = "lasso", group = "group_lasso", mcp = "mcp", ssl = "ssl",
            twin.b = "twin", fused = "fused_lasso")

designs <- do.call(rbind, lapply(names(m$designs), function(nm) {
  s <- m$designs[[nm]]; r <- m$results[[nm]]$reference
  data.frame(design = nm, key = key_of[[s$penalty]], penalty = s$penalty, family = s$family,
             shape = s$shape, n = s$n, p = s$p, nonzero = s$k, rho = if (is.null(s$rho)) NA else s$rho,
             nlambda = s$nlambda, ratio = if (is.null(s$ratio)) NA else s$ratio,
             lambda_max = max(r$lambda), lambda_min = min(r$lambda),
             comparator = if (is.na(s$comparator)) NA_character_ else s$comparator,
             like_for_like = !is.na(s$comparator) && !(s$penalty == "mcp" && s$family == "binomial"),
             ref_certified = sum(r$certified), ref_points = length(r$certified),
             ref_max_kkt = max(r$kkt), ref_max_kkt_recomputed = max(r$my_kkt),
             ref_seconds = r$seconds, df_min = min(r$df), df_max = max(r$df),
             seed = r$seed, stringsAsFactors = FALSE)
}))

# The fused lasso has no design matrix (x = NULL, n = p). run.R labels it
# "signal"; runs made before that label existed called it "tall".
designs$shape[designs$penalty == "fused"] <- "signal"

ladders <- do.call(rbind, lapply(names(m$results), function(nm) {
  r <- m$results[[nm]]
  do.call(rbind, lapply(setdiff(names(r), "reference"), function(sv) {
    l <- r[[sv]]$ladder; l$design <- nm
    l$key <- if (sv == "sparsenal") key_of[[m$designs[[nm]]$penalty]] else sv
    l
  }))
}))
ladders$accuracy <- pmax(ladders$max_gap, ladders$max_kkt)

first_q <- function(l) { q <- l[l$qualifies & is.finite(l$seconds), ]; if (nrow(q)) q[which.min(q$order), ] else NULL }
headline <- do.call(rbind, lapply(designs$design, function(nm) {
  dz <- designs[designs$design == nm, ]
  ls <- ladders[ladders$design == nm & ladders$solver == "sparsenal", ]
  qs <- first_q(ls); def <- ls[ls$setting == "tol = 1e-06", ]
  if (!nrow(def)) def <- data.frame(seconds = NA_real_, max_gap = NA_real_, max_kkt = NA_real_)
  fs <- is.finite(ls$max_gap)
  pick <- function(x) if (is.null(qs)) NA else x
  out <- data.frame(design = nm, key = dz$key, family = dz$family, shape = dz$shape, n = dz$n, p = dz$p,
    sparsenal_reached = !is.null(qs),
    sparsenal_setting = pick(qs$setting), sparsenal_seconds = pick(qs$seconds),
    sparsenal_gap = pick(qs$max_gap), sparsenal_kkt = pick(qs$max_kkt),
    sparsenal_best_gap = min(ls$max_gap[fs]), sparsenal_best_kkt = min(ls$max_kkt[fs]),
    sparsenal_default_seconds = def$seconds, sparsenal_default_gap = def$max_gap,
    sparsenal_default_kkt = def$max_kkt,
    comparator = dz$comparator, like_for_like = dz$like_for_like,
    comparator_reached = NA, comparator_setting = NA_character_, comparator_seconds = NA_real_,
    comparator_best_gap = NA_real_, comparator_best_kkt = NA_real_,
    comparator_default_seconds = NA_real_, comparator_default_gap = NA_real_,
    comparator_default_kkt = NA_real_, comparator_higher_stationary = NA_integer_,
    comparator_lower = NA_integer_, stringsAsFactors = FALSE)
  if (!is.na(dz$comparator)) {
    lc <- ladders[ladders$design == nm & ladders$solver == dz$comparator, ]
    qc <- first_q(lc)
    out$comparator_reached <- dz$like_for_like && !is.null(qc)
    if (isTRUE(out$comparator_reached)) {
      out$comparator_setting <- qc$setting; out$comparator_seconds <- qc$seconds
    }
    fin <- is.finite(lc$max_gap)
    out$comparator_best_gap <- if (any(fin)) min(lc$max_gap[fin]) else Inf
    out$comparator_best_kkt <- if (any(fin)) min(lc$max_kkt[fin]) else Inf
    out$comparator_default_seconds <- lc$seconds[1]
    out$comparator_default_gap <- lc$max_gap[1]; out$comparator_default_kkt <- lc$max_kkt[1]
    last <- lc[nrow(lc), ]
    out$comparator_higher_stationary <- last$n_higher_stationary
    out$comparator_lower <- last$n_lower
  }
  out$ratio <- out$comparator_seconds / out$sparsenal_seconds
  out
}))

task <- m$results$mcp_binomial$ncvreg$task

# Nonconvex designs: the first ladder point of each solver whose KKT residual
# is at most 1e-6 at every lambda (a stationary path), with the number of
# lambdas at which that path's objective is lower or higher than the
# reference by more than a relative 1e-6 (different stationary points).
stationary <- do.call(rbind, lapply(c("mcp_gaussian", "ssl_gaussian"), function(nm) {
  r <- m$results[[nm]]
  do.call(rbind, lapply(setdiff(names(r), "reference"), function(sv) {
    l <- r[[sv]]$ladder; ok <- which(l$max_kkt <= 1e-6)
    if (!length(ok)) return(data.frame(design = nm, solver = sv, setting = NA, seconds = NA,
                                       n_lower = NA, n_higher = NA, max_gap = NA, min_gap = NA,
                                       first_differ = NA, higher_at_last = NA))
    i <- ok[1]; g <- r[[sv]]$paths[[l$setting[i]]]$gap
    # first_differ: index of the first lambda whose objective differs from the
    # reference by more than 1e-6; higher_at_last: whether the smallest lambda
    # is one of the higher points
    data.frame(design = nm, solver = sv, setting = l$setting[i], seconds = l$seconds[i],
               n_lower = sum(g < -1e-6), n_higher = sum(g > 1e-6), max_gap = max(g), min_gap = min(g),
               first_differ = if (any(abs(g) > 1e-6)) which(abs(g) > 1e-6)[1] else NA_integer_,
               higher_at_last = g[length(g)] > 1e-6)
  }))
}))

# SSL without its first rung (lambda0 = lambda1 = 1, where spike and slab
# coincide and the fit is a lasso with a small penalty that selects nearly n
# predictors): the matched-accuracy rule applied to rungs 2 to nlambda, from
# the per-lambda gaps and residuals stored with each ladder point.
ssl_rest <- do.call(rbind, lapply(c("sparsenal", "SSLASSO"), function(sv) {
  r <- m$results$ssl_gaussian[[sv]]; l <- r$ladder
  q <- vapply(l$setting, function(st) {
    pth <- r$paths[[st]]; k <- -1
    !is.null(pth) && max(pth$gap[k]) <= 1e-6 && max(pth$kkt[k]) <= 1e-6
  }, NA)
  i <- which(q)[1]
  data.frame(solver = sv, setting = if (is.na(i)) NA else l$setting[i],
             seconds = if (is.na(i)) NA else l$seconds[i], qualifying_points = sum(q))
}))
ref_ssl <- m$results$ssl_gaussian$reference
ssl_first <- list(lambda0 = ref_ssl$lambda[1], df = ref_ssl$df[1], kkt = ref_ssl$kkt[1],
                  uncertified = which(!ref_ssl$certified),
                  uncertified_kkt = ref_ssl$kkt[!ref_ssl$certified],
                  first_rung_kkt = lapply(c(sparsenal = "sparsenal", SSLASSO = "SSLASSO"), function(sv)
                    vapply(m$results$ssl_gaussian[[sv]]$paths, function(pth) pth$kkt[1], 0)),
                  # sparsenal's first (loosest) ladder point: the spike rates at
                  # which its objective exceeds the reference by more than 1e-6
                  loose = local({
                    l <- m$results$ssl_gaussian$sparsenal$ladder; g <- m$results$ssl_gaussian$sparsenal$paths[[l$setting[1]]]$gap
                    list(setting = l$setting[1], n_higher = sum(g > 1e-6), first_higher = which(g > 1e-6)[1],
                         max_gap = max(g), max_kkt = l$max_kkt[1])
                  }))

ver <- function(p) tryCatch(as.character(utils::packageVersion(p)), error = function(e) NA_character_)
sysctl <- function(k) tryCatch(system(paste("sysctl -n", k), intern = TRUE), error = function(e) NA_character_)
meta <- list(
  cpu = sysctl("machdep.cpu.brand_string"), cores = as.integer(sysctl("hw.ncpu")),
  memory_gb = as.numeric(sysctl("hw.memsize")) / 2^30,
  os = paste(Sys.info()[["sysname"]], Sys.info()[["release"]]),
  R = R.version.string, blas = sessionInfo()$BLAS,
  versions = vapply(c("sparsenal", "glmnet", "grpreg", "ncvreg", "SSLASSO", "genlasso"), ver, ""),
  reps = max(ladders$runs, na.rm = TRUE), gap_tol = 1e-6, kkt_tol = 1e-6, reference_tol = 1e-10,
  max_other_r = max(ladders$other_r, na.rm = TRUE), quick = quick,
  run_date = format(file.mtime(file.path(odir, "merged.rds")), "%Y-%m-%d"))

summary <- list(designs = designs, ladders = ladders, headline = headline,
                ncvreg_binomial = task, stationary = stationary, ssl_rest = ssl_rest,
                ssl_first = ssl_first, meta = meta)
print(designs[, c("design", "n", "p", "ref_certified", "ref_points", "ref_max_kkt")])
print(headline[, c("design", "sparsenal_reached", "sparsenal_setting", "sparsenal_seconds", "comparator",
                   "comparator_reached", "comparator_setting", "comparator_seconds",
                   "comparator_best_gap", "ratio")], digits = 3)
print(task); print(stationary); print(ssl_rest); str(ssl_first)
if (quick) {
  saveRDS(summary, file.path(odir, "summary.rds"))
} else {
  seeds <- stats::setNames(as.list(designs$seed), designs$design)
  write_results(summary, "benchmark", "summary",
                seed_info = list(rule = 'make_seed("benchmark", <design>)', seeds = seeds))
}
cat("done\n")
