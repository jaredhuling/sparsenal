# Inference figure for the package README, drawn from the saved rejection rates.
# Defines draw_inference(reject, se, file); sourced by figures.R.
draw_inference <- function(reject, se, file) {
  panel <- c(cv_ols = "λ chosen by cross-validation", cv_split = "λ chosen by cross-validation",
             fixed_ols = "λ fixed in advance", fixed_polyhedral = "λ fixed in advance")
  how <- c(cv_ols = "Ordinary least squares test\non the selected predictors",
           cv_split = "Randomized splitting\nsplit_infer(x, y)",
           fixed_ols = "Ordinary least squares test\non the selected predictors",
           fixed_polyhedral = "Conditional inference\nlasso_infer(x, y, lambda)")
  d <- data.frame(key = names(reject), rate = reject, se = se, panel = factor(panel[names(reject)], unique(panel)),
                  how = how[names(reject)], kind = ifelse(grepl("ols", names(reject)), "ordinary", "sparsenal"))
  d$how <- factor(d$how, levels = rev(unique(how)))
  ggplot(d, aes(rate, how, colour = kind)) +
    annotate("rect", xmin = -Inf, xmax = Inf, ymin = -Inf, ymax = Inf, fill = NA) +
    geom_vline(xintercept = 0.05, linetype = 2, colour = "grey50", linewidth = 0.35) +
    geom_linerange(aes(xmin = pmax(rate - 2 * se, 0), xmax = rate + 2 * se), linewidth = 0.7) +
    geom_point(size = 3.6) +
    geom_text(aes(label = sprintf("%.0f%%", 100 * rate)), nudge_y = 0.3, size = 4.2, show.legend = FALSE) +
    facet_wrap(~panel, ncol = 1, scales = "free_y") +
    annotate("text", x = 0.05, y = Inf, label = " nominal 5%", hjust = 0, vjust = 1.4, size = 3.8, colour = "grey40") +
    scale_x_continuous("Data sets in which the tested noise predictor has p < 0.05",
                       labels = function(b) paste0(100 * b, "%"), breaks = seq(0, 0.6, 0.1),
                       limits = c(0, 0.6), expand = expansion(mult = c(0, 0.02))) +
    scale_colour_manual(NULL, values = c(ordinary = "grey45", sparsenal = sn_family_colors[["lasso"]])) +
    labs(y = NULL) + theme_sn(12) +
    theme(legend.position = "none", strip.text = element_text(hjust = 0, face = "bold"),
          axis.text.y = element_text(hjust = 0, colour = "grey15"))
  ggsave(file, width = 8.8, height = 4.1, dpi = 200, bg = "white")
}
if (sys.nframe() == 0L) {
  args <- commandArgs(TRUE)
  source(file.path(args[1], "vignettes", "_style.R")); suppressPackageStartupMessages(library(ggplot2))
  f <- readRDS(file.path(args[2], "facts.rds"))
  draw_inference(f$reject, f$se, file.path(args[2], "README-inference.png"))
}
