# Times at the default settings and at the accuracy criteria of the scaling
# comparison. A missing path has no elapsed time in the corresponding panel.
source("analysis/_common.R")
source("vignettes/_style.R")
suppressPackageStartupMessages(library(ggplot2))
z <- read_results("benchmark", "scaling")$measures
models <- c(lasso_gaussian = "Gaussian lasso", lasso_binomial = "Logistic lasso",
            group_gaussian = "Group lasso")
use <- z$key %in% names(models) & z$p == 1000 & z$measure %in% c("default", "matched") &
  (z$solver == "sparsenal" | z$key != "group_gaussian" & z$solver == "glmnet" |
   z$key == "group_gaussian" & z$solver == "adelie")
a <- z[use, ]
stopifnot(all(a$seconds[a$reached] > 0), !anyDuplicated(a[c("point", "solver", "measure")]))
a$seconds[!a$reached] <- NA_real_
a$panel <- factor(a$key, names(models), unname(models))
a$rule <- factor(a$measure, c("default", "matched"), c("Defaults", "Common criteria"))
a$solver <- factor(a$solver, c("sparsenal", "glmnet", "adelie"))
a <- a[order(a$solver == "sparsenal", a$n), ]
p <- ggplot(a, aes(n, seconds, group = solver, colour = solver, shape = solver, linetype = solver)) +
  geom_line(linewidth = .78, na.rm = TRUE) +
  geom_point(size = 2.35, na.rm = TRUE) +
  facet_grid(rule ~ panel) +
  scale_x_log10(breaks = c(1e3, 3e3, 1e4, 3e4, 1e5), labels = c("1k", "3k", "10k", "30k", "100k"),
                minor_breaks = NULL, expand = expansion(mult = .09)) +
  scale_y_log10(breaks = 10^(-3:3), minor_breaks = NULL,
                labels = function(x) format(x, trim = TRUE, scientific = FALSE, drop0trailing = TRUE)) +
  scale_colour_manual(values = c(sparsenal = "#07538B", glmnet = "#2B3940", adelie = "#A44612")) +
  scale_shape_manual(values = c(sparsenal = 16, glmnet = 17, adelie = 15)) +
  scale_linetype_manual(values = c(sparsenal = "solid", glmnet = "42", adelie = "42")) +
  labs(x = "Observations in thousands (log scale)", y = "Seconds for 50 solutions (log scale)",
       colour = NULL, shape = NULL, linetype = NULL) +
  theme_minimal(base_size = 11.5) +
  theme(legend.position = "top", strip.background = element_rect(fill = "#E2EDF2", colour = NA),
        strip.text = element_text(size = 10.9, colour = "#15394C", face = "bold"),
        axis.text = element_text(colour = "#213D4D"), panel.grid.minor = element_blank(),
        panel.grid.major = element_line(colour = "#DBE5EA", linewidth = .36),
        panel.spacing = grid::unit(9, "pt"), plot.margin = margin(2, 7, 4, 4))
ggsave("man/figures/README-speed-time.png", p, width = 9.6, height = 5.05, dpi = 200, bg = "white")
