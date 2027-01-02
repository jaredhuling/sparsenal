# Scaling benchmark: time to matched accuracy as the sample size n and the
# number of predictors p grow, for sparsenal against glmnet (Gaussian and
# binomial lasso; with adelie, biglasso and ncvreg in the comparator set of
# census/comp.R), grpreg (group lasso; with adelie, sparsegl and gglasso), ncvreg (Gaussian MCP), genlasso
# (fused lasso signal approximator and fused lasso regression) and hqreg
# (Huber lasso, fit_robust() with explicit delta and the decreasing lambda
# vector, one warm-started path; columns exactly standardized and 10% of
# responses shifted by 10 noise standard deviations, delta = 1.345 times the
# nominal noise sd).
#
#   Rscript analysis/benchmark/scaling.R [--quick] [--keys=<key>,...] [--solvers=<package>,...] [--out=<folder>] [--retime=targets] [--max-n=100000]
#
# --retime=targets repeats the default and the first setting to meet each
# accuracy criterion. The release study uses --max-n=100000. A separate
# defaults.R run supplies sparsenal defaults when a looser setting suffices.
# --retime=qualifying runs each ladder setting once
# and times only the first qualifying setting reps times (median), as the
# census does; without it every setting within the cap is timed reps times,
# the protocol of the 2026-11-08 scaling runs. --guards
# adds the stall rule and the predicted-cap skip of helpers.R run_ladder().
#
# --solvers=<package>,... times only these packages (refresh_fused.R).
#
# --keys keeps the points of the named designs (for example
# lasso_gaussian,lasso_binomial,group_gaussian). --out writes the blocks to
# analysis/benchmark/output/<folder>/ instead of scaling/ (quick:
# <folder>-quick/); the reference fits of scaling/ (scaling-quick/) are copied
# there first and never retimed, so that every package at a point, sparsenal
# included, is timed in the same session (the broad comparator set).
#
# Run from the package root, one process, under the memory guard, with no
# other heavy job running (wall times are reported). It reuses the designs,
# reference fits, ladders and matched-accuracy rule of run.R (sourced with
# option sparsenal.benchmark.source_only), with two changes that bound the
# run time: each ladder point is timed reps = 3 times (median reported), and a
# first run above ladder_cap = 120 s without qualifying ends a ladder.
# Blocks are cached in analysis/benchmark/output/scaling/ (quick:
# output/scaling-quick/), so a killed run resumes.
#
# Grid with --max-n=100000. For the fused lasso regression (ordered predictors whose coefficients
# are constant between 20 change points), n = 1,000 to 100,000 at p = 500 and
# p = 100 to 3,000 at n = 3,000, tall designs only, because genlasso adds a
# ridge term when p > n. For the other coefficient penalties, the n axis is n = 1,000 to 100,000 at
# p = 1,000 and the p axis is p = 1,000 to 30,000 at n = 1,000; the two axes
# share the point n = p = 1,000. The fused lasso has no design matrix and
# varies the signal length from 1,000 to 100,000. Each point is one simulated
# data set with 20 nonzero coefficients (4 groups of 5 for the group lasso) or
# 20 change points, seeded by make_seed("benchmark", <point name>). The lambda
# grid has 50 points down to 0.01 lambda_max when n >= p and 0.05 lambda_max
# when p > n (0.001 for the fused lasso).
#
# Each dense matrix with 100,000 rows and 1,000 columns takes 800 MB.
# Allow for standardized copies and package workspaces before choosing max-n.
options(sparsenal.benchmark.source_only = TRUE)
source(file.path("analysis", "benchmark", "run.R"))
reps <- if (quick) 1L else 3L
ladder_cap <- if (quick) 30 else 120
argv <- commandArgs(trailingOnly = TRUE)
argval <- function(k) { v <- sub(paste0("^--", k, "="), "", grep(paste0("^--", k, "="), argv, value = TRUE)); if (length(v)) v else NULL }
base_dir <- file.path("analysis", "benchmark", "output", if (quick) "scaling-quick" else "scaling")
out <- argval("out")
odir <- if (is.null(out)) base_dir else file.path("analysis", "benchmark", "output", if (quick) paste0(out, "-quick") else out)
dir.create(odir, recursive = TRUE, showWarnings = FALSE)

source(file.path("analysis", "benchmark", "scaling_grid.R"))
grid <- scaling_grid(quick)
max_n <- argval("max-n")
if (!is.null(max_n)) {
  limit <- as.numeric(max_n)
  stopifnot(length(limit) == 1L, is.finite(limit), limit > 0)
  grid <- Filter(function(g) g$spec$n <= limit, grid)
  stopifnot(length(grid) > 0L)
}
keys <- argval("keys")
if (!is.null(argval("retime")))
  ladder_retime <- match.arg(argval("retime"), c("every", "qualifying", "targets"))
if (!is.null(argval("solvers"))) only_solvers <- strsplit(argval("solvers"), ",")[[1]]   # time these packages only
if ("--guards" %in% argv) ladder_guards <- TRUE   # stall rule and predicted-cap skip (helpers.R run_ladder)
if (!is.null(keys)) grid <- grid[vapply(grid, function(g) g$key %in% strsplit(keys, ",")[[1]], TRUE)]
if (!identical(odir, base_dir)) for (nm in names(grid)) {
  rf <- paste0(nm, "__reference.rds")
  if (file.exists(file.path(base_dir, rf)) && !file.exists(file.path(odir, rf)))
    file.copy(file.path(base_dir, rf), file.path(odir, rf))
}

results <- list()
for (nm in names(grid)) {
  results[[nm]] <- run_design(nm, grid[[nm]]$spec)
  gc()
}
saveRDS(list(grid = grid, results = results, reps = reps, ladder_cap = ladder_cap, retime = ladder_retime, guards = ladder_guards,
             versions = vapply(unique(c("sparsenal", unlist(lapply(grid, function(g) comparators_of(g$spec))))),
                               function(p) as.character(utils::packageVersion(p)), ""),
             sparsenal_version = as.character(utils::packageVersion("sparsenal")),
             sparsenal_lib = dirname(find.package("sparsenal")), date = date()),
        file.path(odir, "merged.rds"))
logf("\nall scaling points done\n")
