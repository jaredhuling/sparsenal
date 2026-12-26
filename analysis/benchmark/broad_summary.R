# Speed and accuracy against every major package: the README table,
# the colored ratio dot plot and the per-package rows of the benchmark article.
#
#   Rscript analysis/benchmark/broad_summary.R [--quick]
#
# Run from the package root after the "broad" timing stage:
#   census cells   analysis/benchmark/output/census-broad/cells/<id>.rds
#                  (census.R with CENSUS_OUT=analysis/benchmark/output/census-broad;
#                  the lasso path cells of the Gaussian, binomial and Poisson families)
#   scaling points analysis/benchmark/output/scaling-broad/<point>__<solver>.rds
#                  (scaling.R --keys=lasso_gaussian,lasso_binomial,group_gaussian --out=scaling-broad)
# and, for the rows whose comparator is unchanged (MCP: ncvreg; fused lasso:
# genlasso; Huber lasso: hqreg), the results files scaling.rds and defaults.rds.
# --quick reads the quick folders (cells_quick, scaling-broad-quick) and writes
# analysis/benchmark/output/broad-quick/broad.rds and the figure there; the full
# run writes vignettes/articles/results/benchmark/broad.rds through
# write_results() and man/figures/README-broad-speed.png.
#
# Every number is computed here from the blocks; the matrix printed at the end
# is the README table. Protocol of the broad stage: every ladder setting is
# run once and only the first qualifying setting is timed reps times (median),
# in the census and at the scaling points (scaling.R --retime=qualifying); the
# 2026-11-08 scaling runs instead timed every setting reps times. The lasso
# rows, glmnet included, come from the broad census, not from census.rds.
# Ratios are the package's time divided by sparsenal's
# time at matched accuracy (largest relative objective excess and largest
# normalized KKT residual over the path both at most 1e-6), sparsenal and the
# package timed in the same run. A package that does not reach 1e-6 on a
# design enters with the time of its slowest run tried, a lower bound, and is
# counted as not reached. The worst KKT at the default is the largest
# normalized KKT residual over the lambdas the default fit returned; a default
# path that ended early (adelie's early exit, the saturation rule of ncvreg and
# biglasso) is flagged with the number of lambdas returned.
source(file.path("analysis", "_common.R"))
source(file.path("analysis", "benchmark", "census", "comp.R"))     # BENCH_COMPARATORS, BENCH_OMITTED
argv <- commandArgs(trailingOnly = TRUE)
quick <- "--quick" %in% argv
argval <- function(k) { v <- sub(paste0("^--", k, "="), "", grep(paste0("^--", k, "="), argv, value = TRUE)); if (length(v)) v else NULL }
ob <- file.path("analysis", "benchmark", "output")
# --census=<folder> and --scaling=<folder> (under output/) override the block
# folders; --out=<folder> (quick only) the folder of the quick results.
cdir <- file.path(ob, argval("census") %||% "census-broad", if (quick) "cells_quick" else "cells")
sdir <- file.path(ob, argval("scaling") %||% if (quick) "scaling-broad-quick" else "scaling-broad")

.rowlab <- c(lasso_gaussian = "Lasso, Gaussian", lasso_binomial = "Lasso, binomial", lasso_poisson = "Lasso, Poisson",
             group_gaussian = "Group lasso, Gaussian", mcp_gaussian = "MCP, Gaussian",
             fused = "Fused lasso, Gaussian", huber_lasso = "Huber lasso")
.kkt_returned <- function(k) { k <- k[is.finite(k)]; if (length(k)) max(k) else NA_real_ }

## ------------------------------------------------ census lasso path cells
sn_missed <- character()      # designs where sparsenal itself did not reach 1e-6 (kept, ratios NA)
census_rows <- function() {
  fs <- list.files(cdir, pattern = "^lasso__.*__path\\.rds$", full.names = TRUE)
  rows <- list()
  for (f in fs) {
    r <- readRDS(f); sv <- r$path$solvers
    # A cell where sparsenal misses 1e-6 is kept, with every ratio NA, and listed.
    sn_sec <- if (is.null(sv$sparsenal$matched)) NA_real_ else sv$sparsenal$ladder[[sv$sparsenal$matched$label]]$seconds
    if (!is.finite(sn_sec)) sn_missed <<- c(sn_missed, basename(f))
    for (p in names(sv)) {
      z <- sv[[p]]; lad <- Filter(function(l) is.null(l$error), z$ladder)
      reached <- !is.null(z$matched)
      fl <- z$floor %||% attr(z$ladder, "floor")
      # not reached: at the first setting of an accuracy floor (stall rule), else the slowest run tried
      sec <- if (reached) z$ladder[[z$matched$label]]$seconds else if (!is.null(fl)) fl$seconds else
        if (length(lad)) max(vapply(lad, function(l) l$seconds %||% NA_real_, 0), na.rm = TRUE) else NA_real_
      dk <- z$default$score
      rows[[length(rows) + 1L]] <- data.frame(
        source = "census", row = paste0("lasso_", r$row$famkey), design = r$row$design, n = r$n, p = r$p,
        solver = p, reached = reached, seconds = sec,
        setting = if (reached) z$matched$label else if (!is.null(fl)) sprintf("%s (%s)", fl$note, fl$setting$label) else
          if (length(lad)) "not reached" else
          paste("fit failed:", z$ladder[[1]]$error %||% z$default$error %||% "unknown error"),
        ratio = sec / sn_sec, sparsenal_seconds = sn_sec, floor = !is.null(fl),
        default_seconds = z$default$seconds %||% NA_real_,
        default_kkt = if (is.null(dk)) NA_real_ else .kkt_returned(dk$kkt),
        default_gap = if (is.null(dk)) NA_real_ else dk$max_gap,
        default_returned = if (is.null(dk)) NA_integer_ else sum(is.finite(dk$kkt)),
        nlambda = length(r$path$lambda), other_r = max(z$default$other_r %||% 0, vapply(lad, function(l) l$other_r %||% 0, 0)),
        error = z$default$error %||% NA_character_, stringsAsFactors = FALSE)
    }
  }
  do.call(rbind, rows)
}

## ------------------------------------------------- scaling-broad points
scaling_rows <- function() {
  fs <- list.files(sdir, pattern = "__[A-Za-z0-9]+\\.rds$", full.names = TRUE)
  fs <- fs[!grepl("__reference\\.rds$", fs)]
  if (!length(fs)) return(NULL)
  pt <- sub("__[^_]+\\.rds$", "", basename(fs)); sv <- sub("^.*__([^_]+)\\.rds$", "\\1", basename(fs))
  rows <- list()
  for (point in unique(pt)) {
    key <- sub("_n[0-9]+_p[0-9]+$", "", point)
    np <- as.numeric(regmatches(point, regexpr("[0-9]+_p[0-9]+$", point)) |> strsplit("_p") |> unlist())
    get <- function(s) readRDS(fs[pt == point & sv == s])
    if (!"sparsenal" %in% sv[pt == point]) { sn_missed <<- c(sn_missed, paste(point, "(no sparsenal block)")); next }
    sl <- get("sparsenal")$ladder; sq <- sl[sl$qualifies, ]
    sn_sec <- if (nrow(sq)) sq$seconds[1] else NA_real_
    if (!is.finite(sn_sec)) sn_missed <<- c(sn_missed, point)
    for (s in sv[pt == point]) {
      b <- get(s); l <- b$ladder; l <- l[order(l$order), ]
      q <- which(l$qualifies)
      reached <- length(q) > 0
      fl <- b$floor
      sec <- if (reached) l$seconds[q[1]] else if (!is.null(fl)) fl$seconds else suppressWarnings(max(l$seconds, na.rm = TRUE))
      # The default rung: the first rung of a comparator ladder; for sparsenal
      # the rung at its default tol (absent when a looser rung already qualified,
      # then left NA here and taken from defaults.R).
      d1 <- if (s == "sparsenal") match(sprintf("tol = %g", eval(formals(sparsenal::sparsenal)$tol)), l$setting) else 1L
      k1 <- if (is.na(d1)) NULL else b$paths[[l$setting[d1]]]$kkt
      rows[[length(rows) + 1L]] <- data.frame(
        source = "scaling", row = key, design = point, n = np[1], p = np[2], solver = s, reached = reached,
        seconds = if (is.finite(sec)) sec else NA_real_,
        setting = if (reached) l$setting[q[1]] else if (!is.null(fl)) sprintf("%s (%s)", fl$note, fl$setting) else
          if (any(is.finite(l$seconds))) {
            sk <- l$error[!is.na(l$error) & startsWith(l$error, "skipped:")]
            if (length(sk)) paste("not reached;", sk[1]) else "not reached" } else
          paste("fit failed:", l$error[which(!is.na(l$error))[1]]),
        ratio = if (is.finite(sec)) sec / sn_sec else NA_real_, sparsenal_seconds = sn_sec, floor = !is.null(fl),
        default_seconds = if (is.na(d1)) NA_real_ else l$seconds[d1],
        default_kkt = if (is.null(k1)) NA_real_ else .kkt_returned(k1), default_gap = if (is.na(d1)) NA_real_ else l$max_gap[d1],
        default_returned = if (is.null(k1)) NA_integer_ else sum(is.finite(k1)), nlambda = if (is.null(k1)) NA_integer_ else length(k1),
        other_r = max(l$other_r, na.rm = TRUE), error = l$error[1], stringsAsFactors = FALSE)
    }
  }
  do.call(rbind, rows)
}

## ------------------------- unchanged comparators (MCP, fused lasso, Huber lasso)
unchanged_rows <- function() {
  sc <- tryCatch(read_results("benchmark", "scaling", check_version = FALSE)$table, error = function(e) NULL)
  df <- tryCatch(read_results("benchmark", "defaults_broad", check_version = FALSE),
                 error = function(e) tryCatch(read_results("benchmark", "defaults", check_version = FALSE), error = function(e) NULL))
  if (is.null(sc)) return(NULL)
  tb <- sc[sc$target == 1e-6 & sc$key %in% c("mcp_gaussian", "fused_signal", "fused_regression", "huber_lasso"), ]
  s <- tb[tb$solver == "sparsenal", c("point", "seconds")]
  o <- merge(tb, s, by = "point", suffixes = c("", "_sn"))
  dk <- if (is.null(df$scaling)) NULL else df$scaling[, c("point", "solver", "max_kkt", "max_gap")]
  o <- if (is.null(dk)) transform(o, max_kkt = NA_real_, max_gap = NA_real_) else merge(o, dk, by = c("point", "solver"), all.x = TRUE)
  data.frame(source = "scaling (2026-11-08)", row = ifelse(o$key %in% c("fused_signal", "fused_regression"), "fused", o$key),
             design = o$point, n = o$n, p = o$p, solver = o$solver, reached = o$reached, seconds = o$seconds,
             setting = o$setting, ratio = o$seconds / o$seconds_sn, sparsenal_seconds = o$seconds_sn,
             default_seconds = o$default_seconds, default_kkt = o$max_kkt, default_gap = o$max_gap,
             default_returned = NA_integer_, nlambda = 50L, other_r = o$other_r, error = NA_character_, floor = FALSE,
             stringsAsFactors = FALSE)
}

long <- do.call(rbind, Filter(Negate(is.null), list(census_rows(), scaling_rows(), if (!quick) unchanged_rows())))
if (is.null(long) || !nrow(long)) stop("no blocks found in ", cdir, " or ", sdir)
if (length(sn_missed)) warning("sparsenal did not reach 1e-6 on: ", paste(sn_missed, collapse = ", "),
                               "; these designs are kept with ratio NA", call. = FALSE, immediate. = TRUE)

## ------------------------------------- expected against found (partial runs)
# The full broad stage expects every cell of BENCH_BROAD_CELLS (comp.R) and,
# at every lasso, binomial lasso and group lasso scaling point, a block for
# sparsenal and for each package of the point's comparator set. A run with
# fewer is marked partial in broad.rds and in the printed header.
source(file.path("analysis", "benchmark", "scaling_grid.R"))
g <- scaling_grid(quick); g <- g[vapply(g, function(z) z$key %in% c("lasso_gaussian", "lasso_binomial", "group_gaussian"), TRUE)]
exp_blocks <- unlist(lapply(names(g), function(nm) paste0(nm, "__", c("sparsenal", g[[nm]]$spec$comparators), ".rds")))
found_blocks <- intersect(exp_blocks, list.files(sdir))
exp_cells <- if (quick) character() else paste0(BENCH_BROAD_CELLS, ".rds")
found_cells <- intersect(exp_cells, list.files(cdir))
completeness <- data.frame(part = c("census cells", "scaling blocks"), expected = c(length(exp_cells), length(exp_blocks)),
                           found = c(length(found_cells), length(found_blocks)))
partial <- any(completeness$found < completeness$expected)
cat(if (partial) "\nPARTIAL RESULTS: blocks are missing\n" else "\nAll expected blocks found\n")
print(completeness, row.names = FALSE)
if (partial) cat("missing:", paste(c(setdiff(exp_cells, found_cells), setdiff(exp_blocks, found_blocks)), collapse = ", "), "\n")

## ------------------------------------------------------- the README table
# One row per penalty and family; for each package: the median ratio of its
# time to sparsenal's at matched accuracy over the designs (range in the long
# table), the number of designs on which it reached 1e-6, and its worst KKT at
# the default. README rows: the census for the lasso, the scaling points for
# the group lasso, the 2026-11-08 scaling results for the unchanged rows.
readme_src <- function(row) if (startsWith(row, "lasso_")) "census" else if (row == "group_gaussian") "scaling" else "scaling (2026-11-08)"
use <- long[mapply(function(r, s) s == readme_src(r), long$row, long$source), ]
cell <- function(d) {
  if (!nrow(d)) return("")
  med <- stats::median(d$ratio[d$reached]); kk <- suppressWarnings(max(d$default_kkt, na.rm = TRUE))
  sprintf("%s (%d of %d); %s%s", if (is.finite(med)) formatC(med, format = "fg", digits = 2) else "none",
          sum(d$reached), nrow(d), if (is.finite(kk)) formatC(kk, format = "e", digits = 0) else "NA",
          if (any(d$default_returned < d$nlambda, na.rm = TRUE)) "*" else "")
}
pkgs <- unique(c("sparsenal", unlist(BENCH_COMPARATORS)))
rows_present <- intersect(names(.rowlab), unique(use$row))
tab <- do.call(rbind, lapply(rows_present, function(r) {
  d <- use[use$row == r, ]
  sn <- d[d$solver == "sparsenal", ]
  x <- c(Problem = .rowlab[[r]], Designs = as.character(nrow(sn)),
         `sparsenal default KKT` = { k <- suppressWarnings(max(sn$default_kkt, na.rm = TRUE))
           if (is.finite(k)) formatC(k, format = "e", digits = 0) else "see defaults.rds" })
  for (p in setdiff(pkgs, "sparsenal")) x[[p]] <- cell(d[d$solver == p, ])
  as.data.frame(as.list(x), check.names = FALSE, stringsAsFactors = FALSE)
}))
tab <- tab[, c(TRUE, TRUE, TRUE, vapply(tab[, -(1:3)], function(v) any(nzchar(v)), TRUE))]

# The ratio dot plot data (README figure): every design, every comparator.
ratios <- use[use$solver != "sparsenal", c("row", "design", "n", "p", "solver", "reached", "ratio", "seconds",
                                           "sparsenal_seconds", "setting", "other_r")]
ratios$problem <- factor(.rowlab[ratios$row], .rowlab)
.deslab <- c(easy = "easy", corr = "correlated", wide = "wide", tall = "tall", large = "large", sepa = "separable",
             sparse = "sparse x", tecator = "Tecator")
.big <- function(v) format(v, big.mark = ",", scientific = FALSE, trim = TRUE)
ratios$label <- ifelse(ratios$design %in% names(.deslab), .deslab[ratios$design],
                       sprintf("n = %s, p = %s", .big(ratios$n), .big(ratios$p)))

out <- list(long = long, table = tab, ratios = ratios, omitted = BENCH_OMITTED,
            versions = vapply(pkgs, function(p) tryCatch(as.character(utils::packageVersion(p)), error = function(e) NA_character_), ""),
            readme_sources = vapply(rows_present, readme_src, ""), quick = quick,
            completeness = completeness, partial = partial, sparsenal_missed = sn_missed)
options(width = 200)
cat("\nREADME table (cell: median time ratio to sparsenal at matched accuracy (designs reached of designs); worst KKT at the default; * = a default path ended early)\n")
print(tab, row.names = FALSE)
cat("\nPer design and package\n")
print(long[order(long$source, long$row, long$design, long$solver),
           c("source", "row", "design", "solver", "reached", "seconds", "ratio", "setting", "default_kkt", "default_returned", "nlambda", "other_r")],
      row.names = FALSE, digits = 3)
cat("\nOmitted package and family pairs\n"); print(BENCH_OMITTED, row.names = FALSE)

## ------------------------------------------------------------ the figure
if (requireNamespace("ggplot2", quietly = TRUE)) {
  source(file.path("vignettes", "_style.R"))
  source(file.path("analysis", "benchmark", "speed_plots.R"))
  suppressPackageStartupMessages(library(ggplot2))
  g <- draw_broad_ratios(ratios)
  fdir <- if (quick) file.path(ob, argval("out") %||% "broad-quick") else file.path("man", "figures")
  dir.create(fdir, recursive = TRUE, showWarnings = FALSE)
  ggsave(file.path(fdir, "README-broad-speed.png"), g, width = 9, height = 1.2 + 0.32 * length(unique(paste(ratios$row, ratios$design))),
         dpi = 130, bg = "white", limitsize = FALSE)
}
if (quick) {
  dir.create(file.path(ob, argval("out") %||% "broad-quick"), recursive = TRUE, showWarnings = FALSE)
  saveRDS(out, file.path(ob, argval("out") %||% "broad-quick", "broad.rds"))
} else write_results(out, "benchmark", "broad",
                     seed_info = list(census = 'make_seed("t22census", design, size, family, grouped)',
                                      scaling = 'make_seed("benchmark", <point name>)'))
