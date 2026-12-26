# Thumbnail for the gallery card: coefficients of two predictors by state.
#   Rscript analysis/stratified/thumb.R
source(file.path("analysis", "_common.R"))
source(file.path("vignettes", "_style.R"))
B <- read_results("stratified", "summary")$estimate$lambda.1se
grDevices::png(file.path("vignettes", "articles", "figures", "stratified-thumb.png"), width = 400, height = 250)
op <- graphics::par(mar = c(0.5, 0.5, 0.5, 0.5))
plot(NULL, xlim = c(1, nrow(B)), ylim = c(0.2, 3), axes = FALSE, xlab = "", ylab = "")
graphics::box(col = "#D0D0D0")
for (v in c("low_income", "no_hs")) {
  b <- sort(B[, v]); shared <- as.numeric(names(which.max(table(round(b, 8)))))
  graphics::abline(h = shared, col = "#C8C8C8", lwd = 2)
  graphics::points(b, pch = 16, cex = 1.1, col = ifelse(round(b, 8) == shared, "#9A9A9A", "#B3261E"))
}
graphics::text(nrow(B) - 1, max(B[, "low_income"]) + 0.2, "TX", cex = 1.2); graphics::text(2, min(B[, "no_hs"]) - 0.17, "KY", cex = 1.2)
graphics::par(op)
invisible(grDevices::dev.off())
