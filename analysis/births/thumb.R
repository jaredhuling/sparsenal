# Thumbnail for the gallery card: average of each calendar day, smooth curve and selected days.
#   Rscript analysis/births/thumb.R
source(file.path("analysis", "_common.R"))
source(file.path("vignettes", "_style.R"))
r <- read_results("births", "summary")
a <- r$estimates$mcp$lambda.1se
center <- mean(a$season)
y <- function(v) 100 * (exp(v - center) - 1)
means <- r$day_means - mean(r$day_means - a$season - a$day)
grDevices::png(file.path("vignettes", "articles", "figures", "births-thumb.png"), width = 400, height = 250)
op <- graphics::par(mar = c(0.5, 0.5, 0.5, 0.5))
plot(y(means), pch = 16, cex = 0.45, col = "#B0B0B0", axes = FALSE, xlab = "", ylab = "")
graphics::box(col = "#D0D0D0")
on <- which(abs(a$day) > log(1.05))
graphics::segments(on, y(a$season[on]), on, y((a$season + a$day)[on]), col = sn_family_colors[["mcp"]], lwd = 1.5)
graphics::points(on, y((a$season + a$day)[on]), pch = 16, cex = 0.8, col = sn_family_colors[["mcp"]])
graphics::lines(y(a$season), lwd = 2.5, col = sn_family_colors[["mcp"]])
graphics::par(op)
grDevices::dev.off()
