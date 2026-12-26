# Thumbnail for the gallery card: the fitted age contribution to log FEV1 of
# the group lasso, group MCP and group TWIN selection fits and of mgcv
# (selection fits only, available in practice).
#   Rscript analysis/spirometry/thumb.R
source(file.path("analysis", "_common.R"))
source(file.path("vignettes", "_style.R"))
r <- read_results("spirometry", "summary")
drawn_first <- c("mgcv", "group_twin", "group_lasso", "group_mcp")
age <- do.call(rbind, lapply(drawn_first, function(k) {
  z <- r$curves[[k]]
  z <- z[z$term == "RIDAGEYR", ]
  data.frame(method = factor(k, levels = drawn_first), x = z$x, estimate = z$estimate)
}))
p <- ggplot2::ggplot(age, ggplot2::aes(x, estimate, color = method, linetype = method, linewidth = method)) +
  ggplot2::geom_hline(yintercept = 0, color = "grey90", linewidth = 0.4) +
  ggplot2::geom_line() +
  sn_scale_color(drawn_first, guide = "none") + sn_scale_linetype(drawn_first, guide = "none") +
  sn_scale_linewidth(drawn_first, guide = "none") +
  ggplot2::theme_void() +
  ggplot2::theme(panel.border = ggplot2::element_rect(colour = "grey80", fill = NA, linewidth = 0.4),
                 plot.margin = ggplot2::margin(4, 4, 4, 4))
grDevices::png(file.path("vignettes", "articles", "figures", "spirometry-thumb.png"), width = 400, height = 250, res = 96)
print(p)
grDevices::dev.off()
