# Summarize the selection-check blocks (output/selection/res_<point>.rds,
# written by study.R) into output/selection/summary.csv, one row per point and
# fit, read by analysis/benchmark/summarize_selection.R. Columns: gap and kkt,
# the fit's largest relative objective gap and KKT residual over the path;
# nlam_diff, the number of lambdas at which its selected set differs from the
# reference's; FI and FE, variables included and omitted relative to the reference,
# summed over the lambdas; FE_rel_max, the largest reference |coefficient| of an
# omitted variable relative to the largest reference |coefficient| at
# that lambda; FI_ref_score and FI_ref_score_min, the largest and smallest
# reference |g_j| / lambda over the added variables (1 is the
# threshold for entering), the minimum leaving out lambdas at which every
# added coefficient is below 1e-12 (numerical zeros); FE_fit_score,
# the largest fit-side |g_j| / lambda of an omitted variable;
# sens_FI_FE, FI/FE at each nonzero threshold in THR.
#   Rscript analysis/benchmark/selection/summarize_study.R
S <- paste0(file.path("analysis", "benchmark", "output", "selection"), "/")
THR <- c(0, 1e-10, 1e-8, 1e-6, 1e-4); MAIN <- 2
fs <- list.files(S, "^res_.*rds$"); rows <- list()
mx <- function(x) if (!length(x)) 0 else if (all(is.na(x))) NA_real_ else max(x, na.rm = TRUE)
for (f in fs) { r <- readRDS(paste0(S, f)); nm <- r$name
  for (lab in names(r$results)) { x <- r$results[[lab]]
    if (!is.null(x$skipped)) { rows[[length(rows) + 1]] <- data.frame(point = nm, fit = lab, setting = x$skipped); next }
    stopifnot(identical(r$protocol, "common-grid-v2"), x$cmp$m == 50L,
              length(x$cmp$rmse_rel) == 50L, all(is.finite(x$cmp$rmse_rel)))
    R <- x$cmp$res[seq_len(x$cmp$m)]
    pm <- function(k) { P <- lapply(R, function(z) z$per[[k]]); list(
      nd = sum(vapply(P, function(q) q$nfe + q$nfi > 0, TRUE)), fi = sum(vapply(P, `[[`, 0, "nfi")), fe = sum(vapply(P, `[[`, 0, "nfe")),
      fe_ref = mx(vapply(P, `[[`, 0, "fe_maxref")), fi_fit = mx(vapply(P, `[[`, 0, "fi_maxfit")),
      fe_rel = mx(mapply(function(q) if (q$nfe) q$fe_maxref / q$med else 0, P)), fi_rel = mx(mapply(function(q) if (q$nfi) q$fi_maxfit / q$med else 0, P)),
      fe_fitscore = mx(unlist(lapply(P, `[[`, "fe_score_fit"))), fe_refscore_min = { v <- unlist(lapply(P, `[[`, "fe_score_ref")); if (length(v)) min(v) else NA },
      fi_refscore = mx(unlist(lapply(P, `[[`, "fi_score_ref"))), fi_refscore_min = { v <- unlist(lapply(P, function(q) if (q$nfi && q$fi_maxfit > 1e-12) q$fi_score_ref)); if (length(v)) min(v) else NA }, fe_relmax = mx(unlist(lapply(P, `[[`, "fe_rank_ref")))) }
    a <- pm(MAIN)
    cd <- max(vapply(R, function(z) z$coefdiff, 0)) / max(vapply(R, function(z) z$mxref, 0))
    sens <- vapply(seq_along(THR), function(k) { p <- pm(k); sprintf("%d/%d", p$fi, p$fe) }, "")
    rows[[length(rows) + 1]] <- data.frame(point = nm, fit = lab, setting = x$label, sec = round(x$seconds, 1), gap = signif(x$max_gap, 2), kkt = signif(x$max_kkt, 2),
      nlam_diff = a$nd, FI = a$fi, FE = a$fe, FE_maxbref = signif(a$fe_ref, 2), FE_rel_med = signif(a$fe_rel, 2), FE_rel_max = a$fe_relmax, FE_fit_score = signif(a$fe_fitscore, 4),
      FI_maxbfit = signif(a$fi_fit, 2), FI_rel_med = signif(a$fi_rel, 2), FI_ref_score = signif(a$fi_refscore, 5), FI_ref_score_min = a$fi_refscore_min,
      coefdiff_rel = signif(cd, 2), sens_FI_FE = paste(sens, collapse = " | "),
      rmse_rel_max = max(x$cmp$rmse_rel), mean_diff_max = max(x$cmp$mean_max),
      nref_total = {
        sum(vapply(R, function(z) z$nref, 0)) }) } }
fields <- c("sec","gap","kkt","nlam_diff","FI","FE","FE_maxbref","FE_rel_med","FE_rel_max","FE_fit_score","FI_maxbfit","FI_rel_med","FI_ref_score","FI_ref_score_min","coefdiff_rel","sens_FI_FE","rmse_rel_max","mean_diff_max","nref_total")
D <- do.call(rbind, lapply(rows, function(z) {
  for (n in setdiff(fields, names(z))) z[[n]] <- NA
  z[c("point", "fit", "setting", fields)]
}))
options(width = 250); D <- D[order(D$point), ]
write.csv(D, paste0(S, "summary.csv"), row.names = FALSE)
print(D[, c("point","fit","setting","gap","kkt","nlam_diff","FI","FE")], row.names = FALSE)
cat("\n"); print(D[D$FI + D$FE > 0 & !is.na(D$FI), c("point","fit","FE_maxbref","FE_rel_med","FE_rel_max","FE_fit_score","FI_maxbfit","FI_rel_med","FI_ref_score","coefdiff_rel")], row.names = FALSE)
cat("\n"); print(D[!is.na(D$sens_FI_FE), c("point","fit","sens_FI_FE")], row.names = FALSE)
cat("\ncoefdiff:\n"); print(D[, c("point","fit","coefdiff_rel")], row.names = FALSE)
# reference support smallest nonzero relative to max

short <- function(s) sub("^lasso_", "", s)
M <- D[!is.na(D$FI), ]
md <- sprintf("| %s | %s | %s | %.1e | %.1e | %d | %d | %d | %.1e | %.2g | %.1e | %.2g | %.4f | %.1e |", short(M$point), M$fit, M$setting, M$gap, M$kkt, M$nlam_diff, M$FI, M$FE, M$FE_maxbref, M$FE_rel_med, M$FI_maxbfit, M$FI_rel_med, M$FE_fit_score, M$coefdiff_rel)
writeLines(md, paste0(S, "table_rows.md"))
