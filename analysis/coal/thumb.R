# Thumbnail for the gallery card: yearly counts with the Poisson fused lasso
# and trend filtering rates at the thinning choice.
#   Rscript analysis/coal/thumb.R
source(file.path("analysis", "_common.R"))
source(file.path("vignettes", "_style.R"))
r <- read_results("coal", "summary")
d <- utils::read.csv(file.path("vignettes", "articles", "data", "coal", "coal_annual.csv"))
grDevices::png(file.path("vignettes", "articles", "figures", "coal-thumb.png"), width = 400, height = 250)
op <- graphics::par(mar = c(0.5, 0.5, 0.5, 0.5))
plot(d$year, d$disasters, pch = 16, cex = 0.6, col = "#B0B0B0", axes = FALSE, xlab = "", ylab = "")
graphics::box(col = "#D0D0D0")
graphics::lines(d$year, r$full$fused$rate_min, type = "s", col = sn_palette[["sparsenal-genlasso"]], lwd = 2.5)
graphics::lines(d$year, r$full$trend$rate_min, col = sn_palette[["sparsenal-genlasso"]], lwd = 2.5, lty = "42")
graphics::par(op)
grDevices::dev.off()
