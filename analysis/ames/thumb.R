# Thumbnail for the gallery card: price and prediction, unusual sales in red.
#   Rscript analysis/ames/thumb.R
source(file.path("analysis", "_common.R"))
r <- read_results("ames", "summary")
houses <- utils::read.csv(file.path("vignettes", "articles", "data", "ames", "ames.csv.gz"))
y <- log(houses$Sale_Price); fitted <- y - r$residual[, "huber"]
usual <- r$condition == "Normal"
grDevices::png(file.path("vignettes", "articles", "figures", "house-prices-thumb.png"), width = 400, height = 250)
op <- graphics::par(mar = c(0.5, 0.5, 0.5, 0.5))
plot(fitted[usual], y[usual], pch = 16, cex = 0.45, col = "#B5B5B5", axes = FALSE, xlab = "", ylab = "", xlim = range(fitted), ylim = range(y))
graphics::abline(0, 1, col = "grey35", lwd = 1.5)
graphics::points(fitted[!usual], y[!usual], pch = 16, cex = 0.6, col = "#B3261E")
graphics::box(col = "#D0D0D0"); graphics::par(op)
invisible(grDevices::dev.off())
